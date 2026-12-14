"""PixelSACJointLearner: fsrl_joint_sel ported onto DSRL-for-pi0.

This is the VLA/pi0 analog of LPS `fsrl_joint_sel`. It extends the noise-space
steering SAC (`PixelSACLearner`, == DSRL) with the two extra pieces of
`fsrl_joint_sel`, so the two can be compared head-to-head on the same pi0 setup:

  * steering (kept):   noise actor + noise critic Q_n(s, z), trained by standard
                       SAC in noise space. z is decoded to a robot action by the
                       frozen pi0 OUTSIDE the jax graph. This is exactly DSRL.
  * action refinement: a `refine_actor` maps the *decoded* pi0 action chunk
                       a_flow = pi0(s, z) to a refined chunk
                           a_refined = refine_actor(s, a_flow),
                       a full conditioned output kept near a_flow by a BC anchor
                       (bc_alpha), clipped to the action range at deploy.
  * action critic:     Q_a(s, a) over decoded action chunks, trained by TD.
                       Because pi0 cannot be called inside the jit update (it is
                       an external openpi model), the backup bootstraps from the
                       *stored* next decoded action, refined by the current actor:
                           Q_a(s,a) <- r + gamma*mask*Q_a_tgt(s', refine(s', a'_next))
                       (LPS decodes in-jit via its own flow net; here we use the
                       stored decoded next action instead.)
  * value selection:   when ACTING (both online data collection AND evaluation),
                       execute argmax_Q_a {a_flow, a_refined}. This mirrors LPS
                       `fsrl_joint_sel.sample_actions`, which main.py uses for
                       rollout and eval alike. The safety net: on precise
                       manipulation refinement tends to overestimate OOD actions
                       and hurt, so selection falls back to the steered flow action.

Joint training: noise SAC + action critic + refine actor are updated together.
Because acting uses selection, the executed action is the *selected* chunk; the
noise critic Q_n(s,z) thus evaluates the deployed composite policy
g(s,z)=select(refine(pi0(s,z))) -- coherent, since g is a deterministic function
of (s,z). Following LPS, the action critic regresses on the EXECUTED action and
its TD target bootstraps from the plain REFINED policy (NO selection), to avoid
injecting max-over-candidates bias into the critic.

pi0 is an external decoder (cannot be re-run inside the jit update), so the flow
action a_flow=pi0(s,z) is STORED at collection time rather than recomputed. NOTE:
this makes a_flow stale w.r.t. the still-improving latent_actor (LPS recomputes it
fresh in-jit). The staleness affects only the refine actor's INPUT distribution;
the noise/latent side is recomputed fresh every update and is identical to DSRL,
and the deploy-time value selection rejects bad refinements, bounding the harm.

Buffer fields (added by the train loop; the base DSRL buffer ignores them):
  - 'actions'           : noise z                       (existing; the SAC action).
  - 'decoded_actions'   : EXECUTED (selected) pi0 chunk (Q_a regression target).
  - 'flow_actions'      : steered a_flow = pi0(s,z)     (refine input + BC anchor).
  - 'next_flow_actions' : a_flow at the next step       (refined-policy TD backup).
Use `ReplayBufferJoint` (below), which allocates the three extra fields.
"""
import matplotlib
matplotlib.use('Agg')
import pathlib
import copy
import functools
from typing import Dict, Optional, Sequence, Tuple, Union, Any

import numpy as np
import jax
import jax.numpy as jnp
import optax
import flax.linen as nn
from flax.core.frozen_dict import FrozenDict
from flax.training import train_state, checkpoints

from jaxrl2.data.replay_buffer import ReplayBuffer
from jaxrl2.data.augmentations import batched_random_crop, color_transform
from jaxrl2.networks.encoders.networks import PixelMultiplexer, Encoder
from jaxrl2.networks.encoders.impala_encoder import ImpalaEncoder, SmallerImpalaEncoder
from jaxrl2.networks.encoders.resnet_encoderv1 import ResNet18, ResNet34, ResNetSmall
from jaxrl2.networks.encoders.resnet_encoderv2 import ResNetV2Encoder
from jaxrl2.networks.mlp import MLP
from jaxrl2.agents.pixel_sac.actor_updater import update_actor
from jaxrl2.agents.pixel_sac.critic_updater import update_critic
from jaxrl2.agents.pixel_sac.temperature_updater import update_temperature
from jaxrl2.networks.values import StateActionEnsemble
from jaxrl2.utils.target_update import soft_target_update
from jaxrl2.agents.pixel_sac.pixel_sac_learner import PixelSACLearner, TrainState
from jaxrl2.agents.pixel_sac.temperature import Temperature
from jaxrl2.networks.learned_std_normal_policy import TanhMultivariateNormalDiag
from jaxrl2.networks.constants import default_init


# ----------------------------------------------------------------------------- #
# Replay buffer with the two extra decoded-action fields.
# ----------------------------------------------------------------------------- #
class ReplayBufferJoint(ReplayBuffer):
    """ReplayBuffer + 'decoded_actions'/'next_decoded_actions' (flattened pi0
    action chunks) needed by the action critic. Capacity-doubling is generalized
    to grow every field, so the extra arrays survive a resize."""

    def __init__(self, observation_space, action_space, capacity, decoded_action_dim):
        super().__init__(observation_space, action_space, capacity)
        self.decoded_action_dim = int(decoded_action_dim)
        d = self.decoded_action_dim
        self.data['decoded_actions'] = np.empty((self.capacity, d), dtype=np.float32)   # executed (selected) chunk
        self.data['flow_actions'] = np.empty((self.capacity, d), dtype=np.float32)       # a_flow = pi0(s, z)
        self.data['next_flow_actions'] = np.empty((self.capacity, d), dtype=np.float32)  # a_flow at next step
        # EXECUTED chunk at the next step. Needed only by the SARSA-style backup
        # (target_select=3), which replays the deployed policy instead of recomputing it.
        self.data['next_decoded_actions'] = np.empty((self.capacity, d), dtype=np.float32)

    def insert(self, data_dict):
        if self.size == self.capacity:
            for x in list(self.data.keys()):
                if isinstance(self.data[x], np.ndarray):
                    self.data[x] = np.concatenate((self.data[x], np.empty_like(self.data[x])), axis=0)
                elif isinstance(self.data[x], dict):
                    for y in self.data[x]:
                        self.data[x][y] = np.concatenate((self.data[x][y], np.empty_like(self.data[x][y])), axis=0)
            self.capacity *= 2
        for x in data_dict:
            if x in self.data:
                if isinstance(data_dict[x], dict):
                    for y in data_dict[x]:
                        self.data[x][y][self.size] = data_dict[x][y]
                else:
                    self.data[x][self.size] = data_dict[x]
        self.size += 1


def _make_encoder(encoder_type, encoder_norm, cnn_features, cnn_strides, cnn_padding,
                  use_spatial_softmax, softmax_temperature):
    if encoder_type == 'small':
        return Encoder(cnn_features, cnn_strides, cnn_padding)
    if encoder_type == 'impala':
        return ImpalaEncoder()
    if encoder_type == 'impala_small':
        return SmallerImpalaEncoder()
    if encoder_type == 'resnet_small':
        return ResNetSmall(norm=encoder_norm, use_spatial_softmax=use_spatial_softmax, softmax_temperature=softmax_temperature)
    if encoder_type == 'resnet_18_v1':
        return ResNet18(norm=encoder_norm, use_spatial_softmax=use_spatial_softmax, softmax_temperature=softmax_temperature)
    if encoder_type == 'resnet_34_v1':
        return ResNet34(norm=encoder_norm, use_spatial_softmax=use_spatial_softmax, softmax_temperature=softmax_temperature)
    if encoder_type == 'resnet_small_v2':
        return ResNetV2Encoder(stage_sizes=(1, 1, 1, 1), norm=encoder_norm)
    if encoder_type == 'resnet_18_v2':
        return ResNetV2Encoder(stage_sizes=(2, 2, 2, 2), norm=encoder_norm)
    if encoder_type == 'resnet_34_v2':
        return ResNetV2Encoder(stage_sizes=(3, 4, 6, 3), norm=encoder_norm)
    raise ValueError('encoder type not found!')


class RefineNetwork(nn.Module):
    """(obs_dict_latent, a_flow) -> refined action a_refined (decoded_action_dim),
    a full conditioned output (LPS action_actor style), NOT a residual delta.

    Mirrors StateActionValue: it hands MLP the dict {'states', 'actions'} and lets
    MLP._flatten_dict concatenate the pixel latent + low-dim state + action.

    `identity_init` changes only the PARAMETERISATION, not the function class: the net
    emits a_flow + delta with the delta head zero-initialised, so at step 0 a_ref == a_flow
    EXACTLY and the BC anchor term is exactly 0. The default form must instead LEARN to
    reproduce a 70-dim a_flow before it can add anything, and starts from a random action --
    which is the one cause of the measured early dip that has not been ruled out (delaying
    deployment made it worse; lowering the refine-actor lr cut it 42% but cost final
    performance). A bounded residual gets this property for free, which is why it dips
    -0.042 against this net's -0.208.

    NOTE the reachable set is unchanged -- skip+MLP represents whatever MLP does -- so this
    is NOT the bounded residual: the delta here has no cap, and the BC anchor becomes a
    plain L2 on the delta rather than a pull toward a moving target."""
    hidden_dims: Sequence[int]
    action_dim: int
    identity_init: bool = False

    @nn.compact
    def __call__(self, states, actions, training: bool = False):
        inputs = {'states': states, 'actions': actions}
        if self.identity_init:
            h = MLP(self.hidden_dims, activate_final=True,
                    use_layer_norm=True)(inputs, training=training)
            delta = nn.Dense(self.action_dim,
                             kernel_init=nn.initializers.zeros,
                             bias_init=nn.initializers.zeros)(h)
            return actions + delta
        a_refined = MLP((*self.hidden_dims, self.action_dim), use_layer_norm=True)(inputs, training=training)
        return a_refined


class StochasticRefineNetwork(nn.Module):
    """Stochastic (tanh-Gaussian) refine actor: (s, a_flow) -> distribution over the
    refined action, bounded to [-1, 1]. Enables SAC-style entropy on the refine actor
    (mirrors LearnedStdTanhNormalPolicy but conditioned on a_flow). Full output only."""
    hidden_dims: Sequence[int]
    action_dim: int
    log_std_min: float = -20
    log_std_max: float = 2

    @nn.compact
    def __call__(self, states, actions, training: bool = False):
        inputs = {'states': states, 'actions': actions}
        outputs = MLP(self.hidden_dims, activate_final=True, use_layer_norm=True)(inputs, training=training)
        means = nn.Dense(self.action_dim, kernel_init=default_init(1e-2))(outputs)
        log_stds = nn.Dense(self.action_dim, kernel_init=default_init(1e-2))(outputs)
        log_stds = jnp.clip(log_stds, self.log_std_min, self.log_std_max)
        return TanhMultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds))


def _jitter(key, pixels, num_cameras):
    """Colour jitter, applied PER CAMERA.

    `color_transform` documents an NHWC tensor "with C=3" and unpacks exactly three
    channels (`rgb_to_hsv(*rgb_tuple)`), so a stacked multi-camera image -- cameras are
    concatenated along C, giving 3*num_cameras -- cannot be handed to it whole. This
    mirrors PixelSACLearner._update_jit, which already loops per camera; the joint
    learner's version did not, and would have broken the moment num_cameras > 1.
    num_cameras == 1 takes the original single call, unchanged."""
    if num_cameras > 1:
        for i in range(num_cameras):
            sl = pixels[:, :, :, i * 3:(i + 1) * 3]
            pixels = pixels.at[:, :, :, i * 3:(i + 1) * 3].set(
                (color_transform(key, sl.astype(jnp.float32) / 255.) * 255).astype(jnp.uint8))
        return pixels
    return (color_transform(key, pixels.astype(jnp.float32) / 255.) * 255).astype(jnp.uint8)


def _aug(rng, batch, color_jitter, aug_next, num_cameras):
    """Image augmentation, mirroring PixelSACLearner._update_jit.

    The random crop is deliberately JOINT across cameras: `random_crop` zeroes the offset
    on the trailing axes, so one crop is applied to every channel. Colour jitter is
    per-camera (see `_jitter`)."""
    aug_pixels = batch['observations']['pixels']
    if batch['observations']['pixels'].squeeze().ndim != 2:
        rng, key = jax.random.split(rng)
        aug_pixels = batched_random_crop(key, batch['observations']['pixels'])
        if color_jitter:
            rng, key = jax.random.split(rng)
            aug_pixels = _jitter(key, aug_pixels, num_cameras)
    observations = batch['observations'].copy(add_or_replace={'pixels': aug_pixels})
    batch = batch.copy(add_or_replace={'observations': observations})
    if aug_next:
        aug_next_pixels = batch['next_observations']['pixels']
        if batch['next_observations']['pixels'].squeeze().ndim != 2:
            rng, key = jax.random.split(rng)
            aug_next_pixels = batched_random_crop(key, batch['next_observations']['pixels'])
            if color_jitter:
                rng, key = jax.random.split(rng)
                aug_next_pixels = _jitter(key, aug_next_pixels, num_cameras)
        next_observations = batch['next_observations'].copy(add_or_replace={'pixels': aug_next_pixels})
        batch = batch.copy(add_or_replace={'next_observations': next_observations})
    return rng, batch


def _refined_action(refine_actor_params, refine_actor, observations, a_flow,
                    residual=False, refine_scale=0.1, stochastic=False, rng=None):
    """Returns (a_refined, log_prob). log_prob is None unless stochastic & sampled.

    - stochastic=True: refine actor outputs a tanh-Gaussian over the action; sample it
      (with log-prob) when rng is given (training), else take the mode (deploy). Full
      output only -- `residual` is ignored in this mode.
    - stochastic=False, residual=False (LPS style): full output refine_actor(s, a_flow),
      anchored to a_flow only by the BC loss.
    - stochastic=False, residual=True: bounded residual a_flow + refine_scale*tanh(out).

    Left unclipped here; clipped to the action range at deploy."""
    out = refine_actor.apply_fn({'params': refine_actor_params}, observations, a_flow)
    if stochastic:
        if rng is None:
            return out.mode(), None
        a_ref, log_prob = out.sample_and_log_prob(seed=rng)
        return a_ref, log_prob
    if residual:
        return a_flow + refine_scale * jnp.tanh(out), None
    return out, None


def _agg(qs, critic_reduction):
    # Non-target aggregation (actor / alias / select): min over all for 'min',
    # else mean (this includes 'redq', whose subset-min applies only to the target).
    return qs.min(axis=0) if critic_reduction == 'min' else qs.mean(axis=0)


def _agg_target(qs, critic_reduction, rng, subset_size):
    """Ensemble aggregation for the critic TD target.
      'redq' -> min over a random subset of `subset_size` critics (REDQ),
      'min'  -> min over the whole ensemble (clipped-ensemble Q),
      else   -> mean.
    Only the bootstrap target is minimized; the actor uses `_agg` (mean)."""
    if critic_reduction == 'min':
        return qs.min(axis=0)
    if critic_reduction == 'redq':
        n = qs.shape[0]
        idx = jax.random.choice(rng, n, shape=(subset_size,), replace=False)
        return jnp.take(qs, idx, axis=0).min(axis=0)
    return qs.mean(axis=0)


def _refine_value(qs, critic_reduction, pessimism):
    """The value the REFINE ACTOR maximizes: ensemble mean minus `pessimism` * ensemble
    std (a lower confidence bound).

    The refine actor is the one component that can leave the data manifold -- it emits a
    full action, not a bounded perturbation -- and with pessimism=0 its only protection is
    the BC anchor. A Q that is wrong-but-confident on an OOD refinement is therefore
    exploited directly, and the only way to suppress that is to crank bc_alpha, which also
    suppresses the useful refinements. Pricing the ensemble spread into the objective
    separates those two concerns: it is what lets the anchor be relaxed safely.

    pessimism=0 reproduces the original `_agg` EXACTLY -- mean for 'mean'/'redq' (REDQ's
    subset-min applies only to the TD target) and min for 'min'."""
    if critic_reduction == 'min':
        return qs.min(axis=0)
    return qs.mean(axis=0) - pessimism * qs.std(axis=0)


def _select_between(a_flow, a_ref, q_flow, q_ref, critic_reduction):
    """The deploy-time rule, as a pure function: take a_ref where its score wins.

    Returns (selected_action, refined_fraction). Ties go to a_ref, matching
    `select_action`'s `>=`."""
    better = _agg(q_ref, critic_reduction) >= _agg(q_flow, critic_reduction)
    return jnp.where(better[..., None], a_ref, a_flow), better.mean()


def update_anchor_alpha(anchor_alpha, delta, anchor_target):
    """Dual ascent on the BC-anchor weight (Lagrangian).

    Minimizing  -alpha * (delta - target)  w.r.t. alpha drives alpha UP while the mean
    absolute deviation delta = E|a_ref - a_flow| exceeds `anchor_target`, and DOWN once it
    is inside budget. Same shape as the SAC temperature update, and it removes bc_alpha
    from the hyperparameter list: you specify the deviation you will tolerate, not the
    penalty that happens to produce it."""

    def loss_fn(params):
        a = anchor_alpha.apply_fn({'params': params})
        loss = -a * (jax.lax.stop_gradient(delta) - anchor_target)
        return loss, {'anchor_alpha_raw': a, 'anchor_alpha_loss': loss}

    grads, info = jax.grad(loss_fn, has_aux=True)(anchor_alpha.params)
    return anchor_alpha.apply_gradients(grads=grads), info


def update_action_critic(action_critic, target_action_critic, refine_actor, batch,
                         critic_reduction, residual, refine_scale, stochastic, rng, redq_subset,
                         critic=None, target_select=0):
    """TD for the decoded-action critic. Like LPS fsrl_joint_sel: regress Q_a on the
    EXECUTED (selected) action, bootstrap from the plain REFINED policy at s' (no
    selection) applied to the stored next flow action. For a stochastic refine actor
    a_next is a SAMPLE from the refine policy at s' (no entropy backup). The target
    ensemble aggregation follows critic_reduction (mean / min / redq subset-min).

    `target_select` makes the BACKUP evaluate the policy that is actually deployed.
    By default three different policies are in play at once: Q_a regresses on the
    EXECUTED (selected) action, its backup bootstraps from the refined-but-UNSELECTED
    policy, and Q_n is aliased to the value of the un-refined flow action -- while what
    runs is select(a_flow, a_ref). This aligns the backup with deployment:
    Each mode is ONE selection rule applied EVERYWHERE -- backup, alias, and deployment --
    because a target that assumes a different rule than the one being run just relocates
    the inconsistency instead of removing it.
      0 -- off, the original refined-unselected bootstrap (deploy rule unchanged).
      1 -- the deploy rule as it already is, Q_a_tgt(s', a'_ref) vs Q_n(s', z') on the
           stored next steering noise, now also used in the backup. Nothing changes at
           deploy. Faithful, but it puts the noise critic -- which has NO target network
           and is only co-scaled to Q_a by the aliasing regression -- inside a TD target.
      2 -- switch the rule itself to Q_a on BOTH sides, in the backup AND in
           `select_action`. One network, so a common offset cancels and only the action
           difference decides. This is already the deploy rule of PixelResidualLearner,
           whose select_action forces z=None.
      3 -- SARSA: replay the stored EXECUTED next action instead of recomputing a
           selection. Consistent with deployment and free of max-over-candidates bias
           (modes 1 and 2 buy consistency by paying that bias), but the stored action is
           off-policy -- chosen by an older refine actor. Deploy rule unchanged.
    The original code deliberately avoided selection here to keep max-over-candidates
    bias out of the backup. That bias is real, but it is a max over TWO candidates, and
    REDQ's subset-min already applies to this target -- so it is a knob, not a default."""
    key_ref, key_redq = jax.random.split(rng)
    if target_select == 3:
        # SARSA-style: bootstrap from the action that was ACTUALLY EXECUTED at s'. The
        # deployed policy is evaluated by REPLAYING it rather than recomputing it, so the
        # consistency comes without the overestimation a max over candidates introduces --
        # and with no refine-actor forward at s' at all, so it is also the cheapest backup
        # of the three. The cost is off-policy staleness: the stored action was selected by
        # an older refine actor and an older critic, and the gap widens as the buffer ages.
        a_next = batch['next_decoded_actions']
        # Fraction where the executed action was NOT the flow action, i.e. the refinement
        # was selected at collection time -- select_refined_frac, measured at s'.
        sel_frac = (jnp.abs(a_next - batch['next_flow_actions']).max(axis=-1) > 1e-6).mean()
        next_qs = target_action_critic.apply_fn({'params': target_action_critic.params},
                                                batch['next_observations'], a_next)
        next_q = _agg_target(next_qs, critic_reduction, key_redq, redq_subset)
        target_q = jax.lax.stop_gradient(
            batch['rewards'] + batch['discount'] * batch['masks'] * next_q)

        def loss_fn_sarsa(params):
            qs = action_critic.apply_fn({'params': params}, batch['observations'],
                                        batch['decoded_actions'])
            loss = ((qs - target_q) ** 2).mean()
            return loss, {'action_critic_loss': loss, 'action_q': qs.mean(),
                          'target_select_frac': sel_frac}

        grads, info = jax.grad(loss_fn_sarsa, has_aux=True)(action_critic.params)
        return action_critic.apply_gradients(grads=grads), info

    a_next, _ = _refined_action(refine_actor.params, refine_actor,
                                batch['next_observations'], batch['next_flow_actions'],
                                residual, refine_scale, stochastic, key_ref)
    sel_frac = jnp.asarray(1.0, jnp.float32)
    if target_select:
        a_flow_next = batch['next_flow_actions']
        q_ref_next = target_action_critic.apply_fn({'params': target_action_critic.params},
                                                   batch['next_observations'], a_next)
        if target_select == 1 and critic is not None:
            q_flow_next = critic.apply_fn({'params': critic.params},
                                          batch['next_observations'], batch['next_actions'])
        else:
            q_flow_next = target_action_critic.apply_fn({'params': target_action_critic.params},
                                                        batch['next_observations'], a_flow_next)
        a_next, sel_frac = _select_between(a_flow_next, a_next, q_flow_next, q_ref_next,
                                           critic_reduction)
    next_qs = target_action_critic.apply_fn({'params': target_action_critic.params},
                                            batch['next_observations'], a_next)
    next_q = _agg_target(next_qs, critic_reduction, key_redq, redq_subset)
    target_q = batch['rewards'] + batch['discount'] * batch['masks'] * next_q
    target_q = jax.lax.stop_gradient(target_q)

    def loss_fn(params):
        qs = action_critic.apply_fn({'params': params}, batch['observations'], batch['decoded_actions'])
        loss = ((qs - target_q) ** 2).mean()
        return loss, {'action_critic_loss': loss, 'action_q': qs.mean(),
                      'target_select_frac': sel_frac}

    grads, info = jax.grad(loss_fn, has_aux=True)(action_critic.params)
    return action_critic.apply_gradients(grads=grads), info


def update_refine_actor(refine_actor, action_critic, batch, bc_alpha, critic_reduction,
                        residual, refine_scale, stochastic, refine_temp, rng,
                        anchor_alpha, use_anchor_lagrangian, anchor_kappa, anchor_alpha_max,
                        refine_pessimism):
    """Update the refine actor.

    - Deterministic (default): FQL-normalized value maximization + BC anchor.
    - Stochastic (SAC): maximize Q_a minus entropy penalty, i.e.
          L = mean( alpha_ref * logpi - Q_a(s, a_ref) ) + bc_alpha * ||a_ref - a_flow||^2,
      with a_ref ~ pi_ref(.|s, a_flow); alpha_ref is auto-tuned (like the latent actor).
    In residual mode the bound is the anchor, so run with bc_alpha=0.

    Three optional upgrades over a FIXED SCALAR anchor. All are exact no-ops at their
    defaults (anchor_kappa=0, use_anchor_lagrangian=False, refine_pessimism=0), so the
    published bc3_m5 numbers reproduce bit-for-bit.

    WHY THEY EXIST. A constant bc_alpha spends the SAME deviation budget in every state.
    That is structurally what a bounded residual (a_flow + scale*tanh) does as well -- the
    two differ only in soft-vs-hard, which is why they score so alike. To beat a bound you
    have to do something a bound cannot: allocate the budget by state.

    * anchor_kappa -- STATE-DEPENDENT anchor. Per-sample weight
          w_i = (1 - kappa) + kappa * u_i / mean(u),   u_i = std_ensemble Q_a(s_i, a_ref_i)
      tightens the anchor where the critics disagree (the refinement is heading
      off-manifold) and relaxes it where they agree. mean(w) == 1 BY CONSTRUCTION, so
      kappa redistributes the budget without changing its total -- the ablation isolates
      allocation from strength, and any gain cannot be explained as "just a weaker anchor".
    * use_anchor_lagrangian -- AUTO-TUNED anchor. Rather than hand-picking bc_alpha,
      constrain the mean absolute deviation E|a_ref - a_flow| to `anchor_target` and let
      dual ascent find alpha. Deviation is in the same units as the residual bound, so
      --anchor_target 0.1 grants exactly residrefine's average budget, allocated by value
      instead of uniformly: the cleanest possible head-to-head.
    * refine_pessimism -- see `_refine_value`. Lets the anchor relax without inviting
      OOD exploitation.
    """
    a_flow = batch['flow_actions']

    def loss_fn(params):
        a_ref, log_prob = _refined_action(params, refine_actor, batch['observations'], a_flow,
                                          residual, refine_scale, stochastic, rng)
        qs = action_critic.apply_fn({'params': action_critic.params}, batch['observations'], a_ref)
        q = _refine_value(qs, critic_reduction, refine_pessimism)

        # Per-sample anchor terms. sq is the squared penalty that actually drives the
        # gradient; dev is the mean ABSOLUTE deviation, reported and constrained because it
        # is directly comparable to the residual bound refine_scale.
        sq = jnp.mean((a_ref - a_flow) ** 2, axis=-1)             # (batch,)
        dev = jnp.mean(jnp.abs(a_ref - a_flow), axis=-1)          # (batch,)
        u = jax.lax.stop_gradient(qs.std(axis=0))                 # ensemble disagreement
        w = (1.0 - anchor_kappa) + anchor_kappa * u / (u.mean() + 1e-6)   # mean(w) == 1
        bc_loss = jnp.mean(w * sq)

        if use_anchor_lagrangian:
            alpha_eff = jax.lax.stop_gradient(
                jnp.clip(anchor_alpha.apply_fn({'params': anchor_alpha.params}),
                         0.0, anchor_alpha_max))
        else:
            alpha_eff = jnp.asarray(bc_alpha, jnp.float32)

        # 'refine_bc' stays the UNWEIGHTED mean so it remains comparable across kappa.
        diag = {'refine_q': q.mean(), 'refine_bc': jnp.mean(sq),
                'refine_delta': dev.mean(), 'refine_delta_std': dev.std(),
                'refine_delta_max': dev.max(), 'refine_q_ens_std': u.mean(),
                'anchor_alpha': alpha_eff, 'anchor_w_std': w.std()}
        if stochastic:
            alpha = refine_temp.apply_fn({'params': refine_temp.params})
            loss = (alpha * log_prob).mean() - q.mean() + alpha_eff * bc_loss
            info = {'refine_loss': loss, 'refine_entropy': -log_prob.mean(),
                    'refine_alpha': alpha, **diag}
        else:
            lam = jax.lax.stop_gradient(1.0 / (jnp.abs(q).mean() + 1e-6))
            q_loss = -lam * q.mean()
            loss = q_loss + alpha_eff * bc_loss
            info = {'refine_loss': loss, **diag}
        return loss, info

    grads, info = jax.grad(loss_fn, has_aux=True)(refine_actor.params)
    return refine_actor.apply_gradients(grads=grads), info


def update_noise_critic_alias(critic, action_critic, batch, critic_reduction,
                              refine_actor=None, residual=False, refine_scale=0.1,
                              stochastic=False, target_select=0):
    """Alias the noise critic onto the action critic (LPS fsrl_joint_sel trick):

        Q_n(s, z)  <-  stop_grad  Q_a(s, a_flow)

    The noise critic is NOT trained by its own reward TD; it is regressed onto the
    action critic evaluated at the base-policy (flow) action. This puts Q_n on the
    SAME scale as Q_a, so the latent actor (maximizes Q_n) and the refine actor
    (maximizes Q_a) optimize one co-scaled value -- fixing the scale mismatch that
    came from training two independent critics.

    Uses the STORED (z, a_flow) = (batch['actions'], batch['flow_actions']) pair, so
    pi0 is never called inside the update. NOTE: this aliases Q_n only over the noise
    values actually visited (stored z); to cover the full noise prior like LPS
    (fresh e), alias over a distilled surrogate f(s,z)~=pi0(s,z) instead."""
    z = batch['actions']
    a_flow = batch['flow_actions']
    a_val, alias_sel = a_flow, jnp.asarray(0.0, jnp.float32)
    if target_select == 3:
        # Match the SARSA backup: value the action that was actually executed from this z.
        # Non-circular (no Q_n in its own target) and in-distribution for Q_a, which
        # regresses on exactly this quantity.
        a_val = batch['decoded_actions']
        alias_sel = (jnp.abs(a_val - a_flow).max(axis=-1) > 1e-6).mean()
    elif target_select and refine_actor is not None:
        # Q_n(s,z) should be the value of what executing z actually leads to, which is the
        # SELECTED action, not the un-refined flow action. Scored by Q_a on BOTH sides on
        # purpose: the deploy rule scores the flow side with Q_n, and Q_n is exactly what
        # is being fit here -- using it would make the target depend on its own output.
        a_ref, _ = _refined_action(refine_actor.params, refine_actor, batch['observations'],
                                   a_flow, residual, refine_scale, stochastic, None)
        q_ref = action_critic.apply_fn({'params': action_critic.params}, batch['observations'], a_ref)
        q_flow = action_critic.apply_fn({'params': action_critic.params}, batch['observations'], a_flow)
        a_val, alias_sel = _select_between(a_flow, a_ref, q_flow, q_ref, critic_reduction)
    qa = action_critic.apply_fn({'params': action_critic.params}, batch['observations'], a_val)
    qa = jax.lax.stop_gradient(_agg(qa, critic_reduction))

    def loss_fn(params):
        qn = critic.apply_fn({'params': params}, batch['observations'], z)
        loss = ((qn - jnp.broadcast_to(qa, qn.shape)) ** 2).mean()
        return loss, {
            'noise_alias_loss': loss,
            'noise_q_mean': qn.mean(),
            'anchor_qa_mean': qa.mean(),
            'alias_select_frac': alias_sel,
        }

    grads, info = jax.grad(loss_fn, has_aux=True)(critic.params)
    return critic.apply_gradients(grads=grads), info


@functools.partial(jax.jit, static_argnames=('critic_reduction', 'color_jitter', 'aug_next',
                                              'num_cameras', 'bc_alpha', 'residual', 'stochastic',
                                              'redq_subset', 'use_anchor_lagrangian',
                                              'target_select', 'no_alias'))
def _update_jit_joint(rng, actor, critic, target_critic_params, temp,
                      action_critic, target_action_critic_params, refine_actor, refine_temp,
                      anchor_alpha,
                      batch, discount, tau, target_entropy, refine_target_entropy,
                      critic_reduction, color_jitter, aug_next, num_cameras, bc_alpha,
                      residual, refine_scale, stochastic, redq_subset,
                      use_anchor_lagrangian, anchor_kappa, anchor_target, anchor_alpha_max,
                      refine_pessimism, target_select, no_alias):
    rng, batch = _aug(rng, batch, color_jitter, aug_next, num_cameras)

    # --- action-space critic Q_a (TD on stored decoded actions): the ANCHOR ---
    key_ac, rng = jax.random.split(rng)
    target_action_critic = action_critic.replace(params=target_action_critic_params)
    new_action_critic, ac_info = update_action_critic(action_critic, target_action_critic, refine_actor,
                                                      batch, critic_reduction, residual, refine_scale,
                                                      stochastic, key_ac, redq_subset,
                                                      critic=critic, target_select=target_select)
    new_target_action_critic_params = soft_target_update(new_action_critic.params,
                                                         target_action_critic_params, tau)
    key_ref, rng = jax.random.split(rng)
    new_refine_actor, refine_info = update_refine_actor(refine_actor, new_action_critic, batch,
                                                        bc_alpha, critic_reduction, residual, refine_scale,
                                                        stochastic, refine_temp, key_ref,
                                                        anchor_alpha, use_anchor_lagrangian, anchor_kappa,
                                                        anchor_alpha_max, refine_pessimism)
    # Dual ascent on the anchor weight, using the deviation the refine actor just produced.
    if use_anchor_lagrangian:
        new_anchor_alpha, aa_info = update_anchor_alpha(anchor_alpha, refine_info['refine_delta'],
                                                         anchor_target)
    else:
        new_anchor_alpha, aa_info = anchor_alpha, {}
    # refine-actor temperature (auto-tuned) -- only when the refine actor is stochastic.
    if stochastic:
        new_refine_temp, rt_info = update_temperature(refine_temp, refine_info['refine_entropy'],
                                                      refine_target_entropy)
        refine_alpha_info = {'refine_temperature': rt_info['temperature'],
                             'refine_temperature_loss': rt_info['temperature_loss']}
    else:
        new_refine_temp, refine_alpha_info = refine_temp, {}

    # --- noise critic Q_n: ALIASED to Q_a(s, a_flow) instead of independent reward TD.
    #     Co-scales Q_n with Q_a and fixes the scale mismatch. No target net / no
    #     entropy backup on Q_n; pi0 is not called (uses stored a_flow). ---
    if no_alias:
        # ABLATION (--no_alias 1): train Q_n by its OWN reward TD -- the original DSRL
        # objective -- instead of regressing it onto Q_a. This deliberately breaks the
        # co-scaling that makes the deploy-time comparison Q_a(s, a_ref) >= Q_n(s, z)
        # meaningful: the two heads then live on independent scales and the gate can
        # collapse to always-refine or never-refine. Selection frequency, not final
        # success, is the metric this ablation is for.
        # Q_n now needs the target network the aliased path never used, so it is updated
        # here too. `no_alias` is a STATIC argname, so with the default 0 this branch is
        # dropped at trace time and the RNG stream is untouched -- the published runs
        # reproduce bit-for-bit.
        key_n, rng = jax.random.split(rng)
        target_critic = critic.replace(params=target_critic_params)
        new_critic, alias_info = update_critic(key_n, actor, critic, target_critic, temp, batch,
                                               discount, critic_reduction=critic_reduction,
                                               redq_subset=redq_subset)
        new_target_critic_params = soft_target_update(new_critic.params, target_critic_params, tau)
        # Re-key onto the aliased path's names so the same log lines / plots keep working.
        alias_info = {'noise_td_loss': alias_info['critic_loss'],
                      'noise_q_mean': alias_info['q'],
                      'noise_target_q': alias_info['target_q']}
    else:
        new_critic, alias_info = update_noise_critic_alias(critic, new_action_critic, batch, critic_reduction,
                                                           refine_actor=new_refine_actor, residual=residual,
                                                           refine_scale=refine_scale, stochastic=stochastic,
                                                           target_select=target_select)
        new_target_critic_params = target_critic_params  # unused (Q_n has no TD target); kept for ckpt compat

    # --- latent (noise) actor maximizes the now co-scaled Q_n (SAC, unchanged) ---
    # REDQ minimizes only the critic TARGET; the actor uses the mean ensemble value.
    actor_cr = 'mean' if critic_reduction == 'redq' else critic_reduction
    key, rng = jax.random.split(rng)
    new_actor, actor_info = update_actor(key, actor, new_critic, temp, batch, critic_reduction=actor_cr)
    new_temp, alpha_info = update_temperature(temp, actor_info['entropy'], target_entropy)

    return (rng, new_actor, new_critic, new_target_critic_params, new_temp,
            new_action_critic, new_target_action_critic_params, new_refine_actor, new_refine_temp,
            new_anchor_alpha,
            {**actor_info, **alpha_info, **ac_info, **refine_info, **alias_info,
             **refine_alpha_info, **aa_info})


class PixelSACJointLearner(PixelSACLearner):

    def __init__(self, seed, observations, actions,
                 decoded_actions=None,
                 bc_alpha: float = 1.0,
                 value_select: bool = True,
                 residual: bool = False,
                 refine_scale: float = 0.1,
                 stochastic_refine: bool = False,
                 redq_subset_size: int = 2,
                 anchor_kappa: float = 0.0,
                 anchor_target: float = -1.0,
                 anchor_alpha_lr: float = 3e-4,
                 anchor_alpha_max: float = 100.0,
                 refine_pessimism: float = 0.0,
                 target_select: int = 0,
                 no_alias: bool = False,
                 refine_lr: Optional[float] = None,
                 refine_identity_init: bool = False,
                 hidden_dims: Sequence[int] = (256, 256),
                 cnn_features=(32, 32, 32, 32), cnn_strides=(2, 1, 1, 1), cnn_padding='VALID',
                 latent_dim: int = 50, encoder_type='resnet_34_v1', encoder_norm='group',
                 use_spatial_softmax=True, softmax_temperature=1, use_bottleneck=True,
                 num_qs: int = 2, critic_lr: float = 3e-4, **kwargs):
        # Build the noise-space SAC (steering) exactly as PixelSACLearner.
        super().__init__(seed, observations, actions, hidden_dims=hidden_dims,
                         cnn_features=cnn_features, cnn_strides=cnn_strides, cnn_padding=cnn_padding,
                         latent_dim=latent_dim, encoder_type=encoder_type, encoder_norm=encoder_norm,
                         use_spatial_softmax=use_spatial_softmax, softmax_temperature=softmax_temperature,
                         use_bottleneck=use_bottleneck, num_qs=num_qs, critic_lr=critic_lr, **kwargs)

        self.bc_alpha = bc_alpha
        self.value_select = value_select
        self.residual = bool(residual)
        self.refine_scale = float(refine_scale)
        self.stochastic_refine = bool(stochastic_refine)
        self.redq_subset = int(redq_subset_size)  # M for critic_reduction='redq'
        # Adaptive-anchor / pessimism knobs. Defaults are exact no-ops: anchor_kappa=0
        # gives a uniform anchor, anchor_target<0 keeps the fixed bc_alpha, and
        # refine_pessimism=0 leaves the refine actor on the plain ensemble mean.
        self.anchor_kappa = float(anchor_kappa)
        self.anchor_target = float(anchor_target)
        self.use_anchor_lagrangian = bool(float(anchor_target) >= 0.0)
        self.anchor_alpha_max = float(anchor_alpha_max)
        self.refine_pessimism = float(refine_pessimism)
        # 0 = original (backup bootstraps the refined-UNSELECTED policy, alias uses a_flow).
        # 1/2 make both value targets evaluate the deployed, selected policy.
        self.target_select = int(target_select)
        self.no_alias = int(no_alias)

        if decoded_actions is None:
            raise ValueError('PixelSACJointLearner needs an example `decoded_actions` '
                             '(flattened pi0 action chunk) to size the action critic / refine actor.')
        self.decoded_action_dim = int(np.prod(decoded_actions.shape[-1:]))

        rng = self._rng
        rng, ac_key, refine_key = jax.random.split(rng, 3)

        if len(hidden_dims) == 1:
            hidden_dims = (hidden_dims[0],) * 3

        # Action-space critic Q_a(s, a_decoded).
        enc = _make_encoder(encoder_type, encoder_norm, cnn_features, cnn_strides, cnn_padding,
                            use_spatial_softmax, softmax_temperature)
        action_critic_def = PixelMultiplexer(
            encoder=enc, network=StateActionEnsemble(hidden_dims, num_qs=num_qs),
            latent_dim=latent_dim, use_bottleneck=use_bottleneck)
        ac_init = action_critic_def.init(ac_key, observations, decoded_actions)
        action_critic = TrainState.create(
            apply_fn=action_critic_def.apply, params=ac_init['params'],
            tx=optax.adam(learning_rate=critic_lr),
            batch_stats=ac_init['batch_stats'] if 'batch_stats' in ac_init else None)

        # Refine actor: (s, a_flow) -> refined action. Deterministic (RefineNetwork) or
        # stochastic tanh-Gaussian (StochasticRefineNetwork, SAC-style with entropy).
        enc2 = _make_encoder(encoder_type, encoder_norm, cnn_features, cnn_strides, cnn_padding,
                             use_spatial_softmax, softmax_temperature)
        self.refine_identity_init = bool(refine_identity_init)
        refine_net = (StochasticRefineNetwork(hidden_dims, self.decoded_action_dim)
                      if self.stochastic_refine
                      else RefineNetwork(hidden_dims, self.decoded_action_dim,
                                         identity_init=self.refine_identity_init))
        refine_def = PixelMultiplexer(
            encoder=enc2, network=refine_net,
            latent_dim=latent_dim, use_bottleneck=use_bottleneck)
        r_init = refine_def.init(refine_key, observations, decoded_actions)
        # The refine actor has always trained at critic_lr (3e-4), not the latent actor's
        # actor_lr (1e-4). That is a seam, not a decision: the LPS reference this was ported
        # from puts EVERY network under one optax.adam(config['lr']) with no per-module
        # override, while the DSRL half kept jaxrl2's own actor_lr -- so each side simply
        # kept the value it arrived with. `refine_lr=None` preserves that exactly; set it to
        # decouple the refine actor from the critics (e.g. 1e-4 to match the latent actor).
        self.refine_lr = float(critic_lr if refine_lr is None else refine_lr)
        refine_actor = TrainState.create(
            apply_fn=refine_def.apply, params=r_init['params'],
            tx=optax.adam(learning_rate=self.refine_lr),
            batch_stats=r_init['batch_stats'] if 'batch_stats' in r_init else None)

        # Auto-tuned temperature for the stochastic refine actor (unused if deterministic).
        rng, rt_key = jax.random.split(rng)
        rt_def = Temperature(1.0)
        self._refine_temp = TrainState.create(
            apply_fn=rt_def.apply, params=rt_def.init(rt_key)['params'],
            tx=optax.adam(learning_rate=3e-4), batch_stats=None)
        self.refine_target_entropy = -float(self.decoded_action_dim) / 2.0

        # Lagrangian dual variable for the BC anchor. Initialized AT the hand-tuned
        # bc_alpha so the constrained run starts from the known-good operating point and
        # adapts away from it, rather than from an arbitrary 1.0.
        # NOTE: deliberately does NOT split `rng`. Temperature's init_fn ignores its key
        # (the param is a constant log), so any key works -- and consuming from the main
        # stream here would shift every later augmentation crop and REDQ subset draw,
        # silently making default runs non-reproducible against the existing sweeps.
        aa_def = Temperature(max(float(bc_alpha), 1e-3))
        self._anchor_alpha = TrainState.create(
            apply_fn=aa_def.apply, params=aa_def.init(jax.random.PRNGKey(0))['params'],
            tx=optax.adam(learning_rate=anchor_alpha_lr), batch_stats=None)

        self._action_critic = action_critic
        self._target_action_critic_params = copy.deepcopy(ac_init['params'])
        self._refine_actor = refine_actor
        self._rng = rng

    def update(self, batch: FrozenDict) -> Dict[str, float]:
        (self._rng, self._actor, self._critic, self._target_critic_params, self._temp,
         self._action_critic, self._target_action_critic_params, self._refine_actor,
         self._refine_temp, self._anchor_alpha, info) = _update_jit_joint(
            self._rng, self._actor, self._critic, self._target_critic_params, self._temp,
            self._action_critic, self._target_action_critic_params, self._refine_actor, self._refine_temp,
            self._anchor_alpha,
            batch, self.discount, self.tau, self.target_entropy, self.refine_target_entropy,
            self.critic_reduction, self.color_jitter, self.aug_next, self.num_cameras,
            self.bc_alpha, self.residual, self.refine_scale, self.stochastic_refine, self.redq_subset,
            self.use_anchor_lagrangian, self.anchor_kappa, self.anchor_target,
            self.anchor_alpha_max, self.refine_pessimism, self.target_select, self.no_alias)
        return info

    def refine_action(self, observations, a_flow):
        """Refine a (flattened) decoded pi0 action chunk (clipped). Deploy/eval helper."""
        a_ref, _ = _refined_action(self._refine_actor.params, self._refine_actor, observations, a_flow,
                                   self.residual, self.refine_scale, self.stochastic_refine, None)
        return np.asarray(jnp.clip(a_ref, -1.0, 1.0))

    def select_action(self, observations, a_flow, z=None, return_info=False):
        """Deploy/eval value selection, LPS fsrl_joint_sel style:

            score the PRE-refinement (flow) side with the NOISE critic  Q_n(s, z),
            score the POST-refinement side with the action critic        Q_a(s, a_refined),
            execute a_refined if Q_a(s, a_refined) >= Q_n(s, z) else a_flow.

        The two sides use DIFFERENT critics on purpose: the flow side is valued by the
        noise critic at the steering noise z (its native input), the refined side by the
        action critic. Aliasing (update_noise_critic_alias) co-scales Q_n with Q_a so the
        comparison is valid. Note Q_n is a smoother, better-covered estimate of the flow
        value than querying Q_a at the (OOD) a_flow input, which is why we score flow with
        Q_n rather than Q_a(a_flow).

        `z` is the (batched) steering noise that produced a_flow; if omitted, falls back
        to Q_a(s, a_flow) for the flow side (old behavior).

        Returns the selected (flattened) action; if return_info, also the fraction of
        samples for which the refined action was chosen (== select_refined_frac)."""
        a_ref_raw, _ = _refined_action(self._refine_actor.params, self._refine_actor,
                                       observations, a_flow, self.residual, self.refine_scale,
                                       self.stochastic_refine, None)
        a_ref = jnp.clip(a_ref_raw, -1.0, 1.0)
        if not self.value_select:
            out = np.asarray(a_ref)
            return (out, 1.0) if return_info else out
        # target_select=2 picks the SELECTION RULE, not just the target: score both sides
        # with Q_a here as well. Changing only the target would move the very inconsistency
        # the flag exists to remove -- the critic would learn the value of a Q_a-vs-Q_a
        # policy while a Q_a-vs-Q_n policy is what runs. Mode 1 needs no change here
        # because Q_a-vs-Q_n is already what deployment does.
        if self.target_select == 2:
            z = None
        qr = self._action_critic.apply_fn({'params': self._action_critic.params}, observations, a_ref)
        if z is not None:
            qf = self._critic.apply_fn({'params': self._critic.params}, observations, z)  # Q_n(s, z)
        else:
            qf = self._action_critic.apply_fn({'params': self._action_critic.params}, observations, a_flow)
        better = (_agg(qr, self.critic_reduction) >= _agg(qf, self.critic_reduction))
        out = np.asarray(jnp.where(better[..., None], a_ref, a_flow))
        if return_info:
            return out, float(np.asarray(better, dtype=np.float32).mean())
        return out

    @property
    def _save_dict(self):
        d = super()._save_dict
        d.update({
            'action_critic': self._action_critic,
            'target_action_critic_params': self._target_action_critic_params,
            'refine_actor': self._refine_actor,
            'refine_temp': self._refine_temp,
            'anchor_alpha': self._anchor_alpha,
        })
        return d

    def restore_checkpoint(self, dir):
        assert pathlib.Path(dir).exists(), f"Checkpoint {dir} does not exist."
        output_dict = checkpoints.restore_checkpoint(dir, self._save_dict)
        self._actor = output_dict['actor']
        self._critic = output_dict['critic']
        self._target_critic_params = output_dict['target_critic_params']
        self._temp = output_dict['temp']
        self._action_critic = output_dict['action_critic']
        self._target_action_critic_params = output_dict['target_action_critic_params']
        self._refine_actor = output_dict['refine_actor']
        # Checkpoints written before the adaptive anchor existed have no 'anchor_alpha';
        # keep the freshly initialized dual variable in that case.
        if 'anchor_alpha' in output_dict:
            self._anchor_alpha = output_dict['anchor_alpha']
        print('restored from ', dir)
