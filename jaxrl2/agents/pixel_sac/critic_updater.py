from typing import Dict, Tuple

import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState

from jaxrl2.data.dataset import DatasetDict
from jaxrl2.types import Params, PRNGKey


def update_critic(
        key: PRNGKey, actor: TrainState, critic: TrainState,
        target_critic: TrainState, temp: TrainState, batch: DatasetDict,
        discount: float, backup_entropy: bool = False,
        critic_reduction: str = 'min',
        redq_subset: int = 2) -> Tuple[TrainState, Dict[str, float]]:
    """SAC critic TD.

    `critic_reduction='redq'` added so the DSRL-only baseline can be run with the same
    ensemble pessimism the joint learner uses; without it the published baseline used `mean`
    while the method used REDQ, and that difference alone is worth +0.045 (measured on the
    bc10 mean-vs-redq pair, 47 tasks x 4 seeds).

    The 'min' and 'mean' paths are UNCHANGED, including the RNG stream: the subset key is
    only drawn inside the 'redq' branch, and `critic_reduction` is a static argname of the
    caller's jit, so the branch is resolved at trace time and no extra split reaches the
    existing configurations. Verified bitwise against the previous implementation."""
    dist = actor.apply_fn({'params': actor.params}, batch['next_observations'])
    next_actions, next_log_probs = dist.sample_and_log_prob(seed=key)
    next_qs = target_critic.apply_fn({'params': target_critic.params},
                                     batch['next_observations'], next_actions)
    if critic_reduction == 'min':
        next_q = next_qs.min(axis=0)
    elif critic_reduction == 'mean':
        next_q = next_qs.mean(axis=0)
    elif critic_reduction == 'redq':
        # min over a random subset of `redq_subset` critics -- the same rule the joint
        # learner applies to Q_a's target (`_agg_target`). Drawn from a key derived from
        # `key` rather than a fresh split of the caller's rng so nothing upstream shifts.
        idx = jax.random.choice(jax.random.fold_in(key, 1), next_qs.shape[0],
                                shape=(redq_subset,), replace=False)
        next_q = jnp.take(next_qs, idx, axis=0).min(axis=0)
    else:
        raise ValueError(f'unknown critic_reduction {critic_reduction!r}')

    target_q = batch['rewards'] + batch["discount"] * batch['masks'] * next_q

    if backup_entropy:
        target_q -= batch["discount"] * batch['masks'] * temp.apply_fn(
            {'params': temp.params}) * next_log_probs

    def critic_loss_fn(
            critic_params: Params) -> Tuple[jnp.ndarray, Dict[str, float]]:
        qs = critic.apply_fn({'params': critic_params}, batch['observations'],
                             batch['actions'])
        critic_loss = ((qs - target_q)**2).mean()
        return critic_loss, {
            'critic_loss': critic_loss,
            'q': qs.mean(),
            'target_actor_entropy': -next_log_probs.mean(),
            'next_actions_sampled': next_actions.mean(),
            'next_log_probs': next_log_probs.mean(),
            'next_q_pi': next_qs.mean(),
            'target_q': target_q.mean(),
            'next_actions_mean': next_actions.mean(),
            'next_actions_std': next_actions.std(),
            'next_actions_min': next_actions.min(),
            'next_actions_max': next_actions.max(),
            'next_log_probs': next_log_probs.mean(),
            
        }

    grads, info = jax.grad(critic_loss_fn, has_aux=True)(critic.params)
    new_critic = critic.apply_gradients(grads=grads)

    return new_critic, info
