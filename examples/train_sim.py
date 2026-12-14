#! /usr/bin/env python
import os
# Tell XLA to use Triton GEMM, this improves steps/sec by ~30% on some GPUs from https://github.com/huggingface/gym-aloha/tree/main?tab=readme-ov-file#-gpu-rendering-egl
xla_flags = os.environ.get('XLA_FLAGS', '')
xla_flags += ' --xla_gpu_triton_gemm_any=True'
os.environ['XLA_FLAGS'] = xla_flags

import pathlib, copy

import jax
from jaxrl2.agents.pixel_sac.pixel_sac_learner import PixelSACLearner
from jaxrl2.utils.general_utils import add_batch_dim
import numpy as np

import gymnasium as gym
import gym_aloha
from gym.spaces import Dict, Box

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from jaxrl2.data import ReplayBuffer
from jaxrl2.utils.wandb_logger import WandBLogger, create_exp_name
import tempfile
from functools import partial
from examples.train_utils_sim import trajwise_alternating_training_loop
import tensorflow as tf
from jax.experimental.compilation_cache import compilation_cache

from openpi.training import config as openpi_config
from openpi.policies import policy_config
from openpi.shared import download

home_dir = os.environ['HOME']
compilation_cache.initialize_cache(os.environ.get(
    'JAX_COMPILATION_CACHE_DIR', os.path.join(home_dir, 'jax_compilation_cache')))

def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description

def shard_batch(batch, sharding):
    """Shards a batch across devices along its first dimension.

    Args:
        batch: A pytree of arrays.
        sharding: A jax Sharding object with shape (num_devices,).
    """
    return jax.tree_util.tree_map(
        lambda x: jax.device_put(
            x, sharding.reshape(sharding.shape[0], *((1,) * (x.ndim - 1)))
        ),
        batch,
    )


class DummyEnv(gym.ObservationWrapper):

    def __init__(self, variant):
        self.variant = variant
        self.image_shape = (variant.resize_image, variant.resize_image, 3 * variant.num_cameras, 1)
        obs_dict = {}
        obs_dict['pixels'] = Box(low=0, high=255, shape=self.image_shape, dtype=np.uint8)
        if variant.add_states:
            if variant.env == 'libero':
                state_dim = 8
            elif variant.env == 'aloha_cube':
                state_dim = 14
            obs_dict['state'] = Box(low=-1.0, high=1.0, shape=(state_dim, 1), dtype=np.float32)
        self.observation_space = Dict(obs_dict)
        self.action_space = Box(low=-1, high=1, shape=(1, 32,), dtype=np.float32) # 32 is the noise action space of pi 0


def main(variant):
    devices = jax.local_devices()
    num_devices = len(devices)
    assert variant.batch_size % num_devices == 0
    print('num devices', num_devices)
    print('batch size', variant.batch_size)
    # we shard the leading dimension (batch dimension) accross all devices evenly
    sharding = jax.sharding.PositionalSharding(devices)
    shard_fn = partial(shard_batch, sharding=sharding)

    # prevent tensorflow from using GPUs
    tf.config.set_visible_devices([], "GPU")
    
    kwargs = variant['train_kwargs']
    if kwargs.pop('cosine_decay', False):
        kwargs['decay_steps'] = variant.max_steps
        
    if not variant.prefix:
        import uuid
        variant.prefix = str(uuid.uuid4().fields[-1])[:5]

    if variant.suffix:
        expname = create_exp_name(variant.prefix, seed=variant.seed) + f"_{variant.suffix}"
    else:
        expname = create_exp_name(variant.prefix, seed=variant.seed)
   
    outputdir = os.path.join(os.environ['EXP'], expname)
    variant.outputdir = outputdir
    if not os.path.exists(outputdir):
        os.makedirs(outputdir)
    print('writing to output dir ', outputdir)
    
    if variant.env == 'libero':
        benchmark_dict = benchmark.get_benchmark_dict()
        task_suite_name = getattr(variant, 'task_suite_name', 'libero_90')
        task_id = getattr(variant, 'task_id', 57)
        task_suite = benchmark_dict[task_suite_name]()
        task = task_suite.get_task(task_id)
        env, task_description = _get_libero_env(task, 256, variant.seed)
        eval_env = env
        variant.task_description = task_description
        variant.task_name = task.name
        variant.env_max_reward = 1
        variant.max_timesteps = 400
    elif variant.env == 'aloha_cube':
        from gymnasium.envs.registration import register
        register(
            id="gym_aloha/AlohaTransferCube-v0",
            entry_point="gym_aloha.env:AlohaEnv",
            max_episode_steps=400,
            nondeterministic=True,
            kwargs={"obs_type": "pixels", "task": "transfer_cube"},
        )
        env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
        eval_env = copy.deepcopy(env)
        variant.env_max_reward = 4
        variant.max_timesteps = 400
        

    # Group runs by task so every task is its own wandb group; job_type tags the method.
    if variant.env == 'libero':
        group_name = f"{variant.task_suite_name}_task{variant.task_id}_{variant.task_name}"
    else:
        group_name = variant.prefix + '_' + variant.launch_group_id
    job_type = variant.get('wandb_job_type', 'DSRL_pi0')
    wandb_output_dir = tempfile.mkdtemp()
    wandb_logger = WandBLogger(variant.prefix != '', variant, variant.wandb_project, experiment_id=expname, output_dir=wandb_output_dir, group_name=group_name, job_type=job_type)

    dummy_env = DummyEnv(variant)
    sample_obs = add_batch_dim(dummy_env.observation_space.sample())
    sample_action = add_batch_dim(dummy_env.action_space.sample())
    print('sample obs shapes', [(k, v.shape) for k, v in sample_obs.items()])
    print('sample action shape', sample_action.shape)
    

    if variant.env == 'libero':
        # pi0.5 (pi05_libero): same flow model as pi0 but pi05=True, action_horizon=10
        # (pi0 was 50), discrete_state_input=False (state stays continuous, like pi0).
        config = openpi_config.get_config("pi05_libero")
        # NOTE: verify this checkpoint path. The pi05_libero *config* starts from
        # pi05_base for finetuning; here we load a LIBERO-finetuned pi0.5 checkpoint for
        # inference (parallel to pi0's checkpoints/pi0_libero). Replace with your own
        # finetuned pi05_libero path if the public asset is unavailable.
        checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero")
    elif variant.env == 'aloha_cube':
        config = openpi_config.get_config("pi05_aloha")
        checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_base")
    else:
        raise NotImplementedError()
    agent_dp = policy_config.create_trained_policy(config, checkpoint_dir)
    # pi0's flow horizon (50 for pi0, 10 for pi05_libero); used to build the seed noise.
    variant.pi_action_horizon = int(config.model.action_horizon)
    print(f"Loaded pi0.5 policy from {checkpoint_dir} (action_horizon={variant.pi_action_horizon})")

    env_budget = int(variant.get('max_env_steps', 0))
    online_buffer_size = (max(1, (env_budget + variant.query_freq - 1) // variant.query_freq)
                          if env_budget > 0 else variant.max_steps // variant.multi_grad_step)

    if variant.algorithm in ('pixel_sac_joint', 'pixel_residual'):
        # pixel_sac_joint (fsrl_joint_sel): noise steering SAC + action refinement + deploy-time
        #   value selection.
        # pixel_residual: residual RL WITHOUT DSRL -- base policy runs with fixed prior noise,
        #   only the residual/refine actor + action critic Q_a are trained (ablation).
        # Both operate on the executed pi0 action chunk = query_freq * env_action_dim (flattened).
        if variant.algorithm == 'pixel_residual':
            from jaxrl2.agents.pixel_sac.pixel_residual_learner import PixelResidualLearner as _JointLearner, ReplayBufferJoint
        else:
            from jaxrl2.agents.pixel_sac.pixel_sac_joint_learner import PixelSACJointLearner as _JointLearner, ReplayBufferJoint
        env_action_dim = {'libero': 7, 'aloha_cube': 14}[variant.env]
        decoded_action_dim = int(variant.query_freq) * env_action_dim
        sample_decoded = np.zeros((1, decoded_action_dim), dtype=np.float32)
        print(f'[{variant.algorithm}] decoded_action_dim = query_freq({variant.query_freq}) * '
              f'env_action_dim({env_action_dim}) = {decoded_action_dim}')
        agent = _JointLearner(
            variant.seed, sample_obs, sample_action,
            decoded_actions=sample_decoded,
            bc_alpha=variant.bc_alpha,
            value_select=bool(variant.value_select),
            residual=bool(variant.get('residual', 0)),
            refine_scale=variant.get('refine_scale', 0.1),
            stochastic_refine=bool(variant.get('stochastic_refine', 0)),
            redq_subset_size=variant.get('redq_subset', 2),
            anchor_kappa=variant.get('anchor_kappa', 0.0),
            anchor_target=variant.get('anchor_target', -1.0),
            anchor_alpha_lr=variant.get('anchor_alpha_lr', 3e-4),
            anchor_alpha_max=variant.get('anchor_alpha_max', 100.0),
            refine_pessimism=variant.get('refine_pessimism', 0.0),
            target_select=variant.get('target_select', 0),
            no_alias=variant.get('no_alias', 0),
            refine_lr=(None if variant.get('refine_lr', -1.0) < 0 else variant.get('refine_lr')),
            refine_identity_init=bool(variant.get('refine_identity_init', 0)),
            **kwargs)
        online_replay_buffer = ReplayBufferJoint(
            dummy_env.observation_space, dummy_env.action_space,
            int(online_buffer_size), decoded_action_dim)
    else:
        # redq_subset_size is inert unless critic_reduction == 'redq'; passing it always
        # keeps the DSRL-only baseline runnable with the same pessimism as the method.
        agent = PixelSACLearner(variant.seed, sample_obs, sample_action,
                                redq_subset_size=variant.get('redq_subset', 2), **kwargs)
        online_replay_buffer = ReplayBuffer(dummy_env.observation_space, dummy_env.action_space, int(online_buffer_size))
    replay_buffer = online_replay_buffer
    replay_buffer.seed(variant.seed)

    # Step-0 evaluation only: run the base pi0 policy (i=0 uses gaussian noise, no
    # steering/refinement) and report its success rate, then exit. Useful to check
    # whether the chosen task is in pi0's competence before launching training.
    if variant.get('eval_only', 0):
        from examples.train_utils_sim import perform_control_eval
        print('=== EVAL ONLY: base pi0 (step 0) ===')
        perform_control_eval(agent, eval_env, 0, variant, wandb_logger, agent_dp)
        return

    trajwise_alternating_training_loop(variant, agent, env, eval_env, online_replay_buffer, replay_buffer, wandb_logger, shard_fn=shard_fn, agent_dp=agent_dp)
 
