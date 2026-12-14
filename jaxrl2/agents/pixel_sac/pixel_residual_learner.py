"""Residual RL WITHOUT DSRL (pixel_residual).

Ablation companion to pixel_sac_joint. The joint learner does noise-space steering SAC
(DSRL) AND action refinement together. This learner keeps ONLY the refinement half:

  * the base policy pi0(.5) runs with FIXED prior (gaussian) noise -- there is NO learned
    noise-space steering actor in the loop (sample_actions returns N(0,1), not a learned z);
  * only the residual / refine actor and the action critic Q_a are trained;
  * deploy value-selection picks between {a_flow, a_refined}, both scored by Q_a (there is
    no noise critic Q_n, so the flow side is Q_a(s, a_flow) -- fine, since the residual box
    keeps a_refined near a_flow where Q_a is in-distribution).

Use --residual 1 --bc_alpha 0 for the bounded-residual form (a_flow + refine_scale*tanh(.)),
or the deterministic full-output + BC form (the pixel_sac_joint default) with --residual 0.

Everything else (encoders, action critic, refine actor, update_action_critic /
update_refine_actor, the ReplayBufferJoint) is reused verbatim from the joint learner; only
the DSRL half (latent actor + noise critic + their temperature/alias) is dropped from the
update, and the steering noise is replaced by the prior.
"""
import functools
from typing import Dict

import numpy as np
import jax
import jax.numpy as jnp
from flax.core.frozen_dict import FrozenDict

from jaxrl2.agents.pixel_sac.temperature_updater import update_temperature
from jaxrl2.utils.target_update import soft_target_update
from jaxrl2.agents.pixel_sac.pixel_sac_joint_learner import (
    PixelSACJointLearner,
    ReplayBufferJoint,  # re-exported for train_sim import convenience
    _aug,
    update_action_critic,
    update_refine_actor,
    update_anchor_alpha,
)

__all__ = ['PixelResidualLearner', 'ReplayBufferJoint']


@functools.partial(jax.jit, static_argnames=('critic_reduction', 'color_jitter', 'aug_next',
                                              'num_cameras', 'bc_alpha', 'residual', 'stochastic',
                                              'redq_subset', 'use_anchor_lagrangian',
                                              'target_select'))
def _update_jit_residual(rng, action_critic, target_action_critic_params, refine_actor, refine_temp,
                         anchor_alpha,
                         batch, tau, refine_target_entropy, critic_reduction, color_jitter, aug_next,
                         num_cameras, bc_alpha, residual, refine_scale, stochastic, redq_subset,
                         use_anchor_lagrangian, anchor_kappa, anchor_target, anchor_alpha_max,
                         refine_pessimism, target_select):
    """Same as _update_jit_joint but WITHOUT the latent actor / noise critic / alias.
    Trains only the action critic Q_a and the residual/refine actor (+ its temperature
    when stochastic)."""
    rng, batch = _aug(rng, batch, color_jitter, aug_next, num_cameras)

    # --- action-space critic Q_a (TD on stored decoded actions) ---
    key_ac, rng = jax.random.split(rng)
    target_action_critic = action_critic.replace(params=target_action_critic_params)
    # This learner has no noise critic (select_action forces z=None), so mode 1 -- which
    # scores the flow side with Q_n -- has no meaning here and collapses to mode 2, which
    # IS this learner's deploy rule.
    new_action_critic, ac_info = update_action_critic(action_critic, target_action_critic, refine_actor,
                                                      batch, critic_reduction, residual, refine_scale,
                                                      stochastic, key_ac, redq_subset,
                                                      critic=None,
                                                      target_select=(2 if target_select else 0))
    new_target_action_critic_params = soft_target_update(new_action_critic.params,
                                                         target_action_critic_params, tau)

    # --- residual / refine actor maximizes Q_a (bounded residual or full+BC) ---
    key_ref, rng = jax.random.split(rng)
    new_refine_actor, refine_info = update_refine_actor(refine_actor, new_action_critic, batch,
                                                        bc_alpha, critic_reduction, residual, refine_scale,
                                                        stochastic, refine_temp, key_ref,
                                                        anchor_alpha, use_anchor_lagrangian, anchor_kappa,
                                                        anchor_alpha_max, refine_pessimism)
    if use_anchor_lagrangian:
        new_anchor_alpha, aa_info = update_anchor_alpha(anchor_alpha, refine_info['refine_delta'],
                                                         anchor_target)
    else:
        new_anchor_alpha, aa_info = anchor_alpha, {}
    if stochastic:
        new_refine_temp, rt_info = update_temperature(refine_temp, refine_info['refine_entropy'],
                                                      refine_target_entropy)
        refine_alpha_info = {'refine_temperature': rt_info['temperature'],
                             'refine_temperature_loss': rt_info['temperature_loss']}
    else:
        new_refine_temp, refine_alpha_info = refine_temp, {}

    return (rng, new_action_critic, new_target_action_critic_params, new_refine_actor, new_refine_temp,
            new_anchor_alpha,
            {**ac_info, **refine_info, **refine_alpha_info, **aa_info})


class PixelResidualLearner(PixelSACJointLearner):
    """Residual RL on a frozen base policy (no DSRL steering). See module docstring.

    Reuses the joint learner's __init__ (it still constructs the latent actor / noise critic,
    but they are never stepped or used here -- a small, harmless memory cost that keeps the
    action-critic / refine-actor construction and checkpoint layout identical to the joint)."""

    def sample_actions(self, observations):
        # Base policy: draw the flow noise from the prior N(0,1); NO learned steering actor.
        # Shape matches the parent's (obs_batch=1, action_dim) so the collection loop's
        # reshape to action_chunk_shape is unchanged.
        self._rng, key = jax.random.split(self._rng)
        z = jax.random.normal(key, (1, int(np.prod(self.action_chunk_shape))))
        return np.asarray(z)

    def select_action(self, observations, a_flow, z=None, return_info=False):
        # No noise critic Q_n here -> always score the flow side with Q_a(s, a_flow) by
        # forcing z=None into the parent's selection (which falls back to Q_a for the flow).
        return super().select_action(observations, a_flow, z=None, return_info=return_info)

    def update(self, batch: FrozenDict) -> Dict[str, float]:
        (self._rng, self._action_critic, self._target_action_critic_params,
         self._refine_actor, self._refine_temp, self._anchor_alpha, info) = _update_jit_residual(
            self._rng, self._action_critic, self._target_action_critic_params,
            self._refine_actor, self._refine_temp, self._anchor_alpha,
            batch, self.tau, self.refine_target_entropy,
            self.critic_reduction, self.color_jitter, self.aug_next, self.num_cameras,
            self.bc_alpha, self.residual, self.refine_scale, self.stochastic_refine, self.redq_subset,
            self.use_anchor_lagrangian, self.anchor_kappa, self.anchor_target,
            self.anchor_alpha_max, self.refine_pessimism, self.target_select)
        return info
