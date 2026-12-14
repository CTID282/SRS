from tqdm import tqdm
import numpy as np
import wandb
import jax
from openpi_client import image_tools
import math
import PIL

def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

def obs_to_img(obs, variant):
    '''
    Convert raw observation to resized image for DSRL actor/critic
    '''
    if variant.env == 'libero':
        # num_cameras=1 (the historical setting) gives the RL encoder the FRONT view only,
        # while pi0.5 itself is fed front + wrist at 224x224 -- so the critic and the refine
        # actor judge fine corrections without ever seeing the gripper. num_cameras=2
        # appends the wrist view along the channel axis (3*num_cameras, matching
        # DummyEnv.image_shape). Colour jitter is applied per camera in the learners'
        # _aug, which is what makes stacking safe.
        cams = [obs["agentview_image"][::-1, ::-1]]
        if getattr(variant, 'num_cameras', 1) > 1:
            cams.append(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    elif variant.env == 'aloha_cube':
        cams = [obs["pixels"]["top"]]
    else:
        raise NotImplementedError()
    if variant.resize_image > 0:
        cams = [np.array(PIL.Image.fromarray(c).resize((variant.resize_image, variant.resize_image)))
                for c in cams]
    return cams[0] if len(cams) == 1 else np.concatenate(cams, axis=-1)

def obs_to_pi_zero_input(obs, variant):
    if variant.env == 'libero':
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(img, 224, 224)
        )
        wrist_img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist_img, 224, 224)
        )
        
        obs_pi_zero = {
                        "observation/image": img,
                        "observation/wrist_image": wrist_img,
                        "observation/state": np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        ),
                        "prompt": str(variant.task_description),
                    }
    elif variant.env == 'aloha_cube':
        img = np.ascontiguousarray(obs["pixels"]["top"])
        img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(img, 224, 224)
        )
        obs_pi_zero = {
            "state": obs["agent_pos"],
            "images": {"cam_high": np.transpose(img, (2,0,1))}
        }
    else:
        raise NotImplementedError()
    return obs_pi_zero

def obs_to_qpos(obs, variant):
    if variant.env == 'libero':
        qpos = np.concatenate(
            (
                obs["robot0_eef_pos"],
                _quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        )
    elif variant.env == 'aloha_cube':
        qpos = obs["agent_pos"]
    else:
        raise NotImplementedError()
    return qpos

def trajwise_alternating_training_loop(variant, agent, env, eval_env, online_replay_buffer, replay_buffer, wandb_logger,
                                       perform_control_evals=True, shard_fn=None, agent_dp=None):
    replay_buffer_iterator = replay_buffer.get_iterator(variant.batch_size)
    if shard_fn is not None:
        replay_buffer_iterator = map(shard_fn, replay_buffer_iterator)

    total_env_steps = 0
    env_budget = int(variant.get('max_env_steps', 0))
    i = 0
    wandb_logger.log({'num_online_samples': 0}, step=i)
    wandb_logger.log({'num_online_trajs': 0}, step=i)
    wandb_logger.log({'env_steps': 0}, step=i)
    
    with tqdm(total=env_budget if env_budget > 0 else variant.max_steps, initial=0) as pbar:
        _deploy_after = int(variant.get('deploy_after', 0))
        _was_deployed = False
        while (total_env_steps < env_budget if env_budget > 0 else i <= variant.max_steps):
            # One-line marker so the protected phase is visible in the offline log.
            _now = (i > 0) and (i >= _deploy_after)
            if _now and not _was_deployed:
                print(f'[deploy] learned policy goes live at gradient step {i} '
                      f'(deploy_after={_deploy_after}); collection was base-policy until now',
                      flush=True)
                _was_deployed = True
            remaining = env_budget - total_env_steps if env_budget > 0 else None
            traj = collect_traj(variant, agent, env, i, agent_dp, env_step_limit=remaining)
            traj_id = online_replay_buffer._traj_counter
            add_online_data_to_buffer(variant, traj, online_replay_buffer)
            total_env_steps += traj['env_steps']
            print('online buffer timesteps length:', len(online_replay_buffer))
            print('online buffer num traj:', traj_id + 1)
            print('total env steps:', total_env_steps)
            
            if variant.get("num_online_gradsteps_batch", -1) > 0:
                num_gradsteps = variant.num_online_gradsteps_batch
            else:
                num_gradsteps = len(traj["rewards"])*variant.multi_grad_step

            if len(online_replay_buffer) > variant.start_online_updates:
                for _ in range(num_gradsteps):
                    # perform first visualization before updating
                    if i == 0:
                        print('performing evaluation for initial checkpoint')
                        if perform_control_evals:
                            perform_control_eval(agent, eval_env, i, variant, wandb_logger, agent_dp)
                        if hasattr(agent, 'perform_eval'):
                            agent.perform_eval(variant, i, wandb_logger, replay_buffer, replay_buffer_iterator, eval_env)

                    # online perform update once we have some amount of online trajs
                    batch = next(replay_buffer_iterator)
                    update_info = agent.update(batch)

                    if env_budget <= 0:
                        pbar.update()
                    i += 1
                        

                    if i % variant.log_interval == 0:
                        update_info = {k: jax.device_get(v) for k, v in update_info.items()}
                        for k, v in update_info.items():
                            if v.ndim == 0:
                                wandb_logger.log({f'training/{k}': v}, step=i)
                            elif v.ndim <= 2:
                                wandb_logger.log_histogram(f'training/{k}', v, i)
                        # Refinement diagnostics to STDOUT as well as wandb: the offline
                        # log files are the only record the analysis scripts can read, and
                        # refine_delta vs the residual bound is the number that says whether
                        # the anchor is doing anything a fixed bound would not.
                        _diag = ['refine_delta', 'refine_delta_std', 'refine_delta_max',
                                 'refine_q_ens_std', 'anchor_alpha', 'anchor_w_std', 'refine_bc',
                                 'target_select_frac', 'alias_select_frac']
                        _have = [(k, update_info[k]) for k in _diag
                                 if k in update_info and np.ndim(update_info[k]) == 0]
                        if _have:
                            print('[refine] step %d  ' % i
                                  + '  '.join(f'{k}={float(v):.4f}' for k, v in _have),
                                  flush=True)
                        # wandb_logger.log({'replay_buffer_size': len(online_replay_buffer)}, i)
                        wandb_logger.log({
                            'replay_buffer_size': len(online_replay_buffer),
                            'episode_return (exploration)': traj['episode_return'],
                            'is_success (exploration)': int(traj['is_success']),
                        }, i)

                    if i % variant.eval_interval == 0:
                        wandb_logger.log({'num_online_samples': len(online_replay_buffer)}, step=i)
                        wandb_logger.log({'num_online_trajs': traj_id + 1}, step=i)
                        wandb_logger.log({'env_steps': total_env_steps}, step=i)
                        if perform_control_evals:
                            perform_control_eval(agent, eval_env, i, variant, wandb_logger, agent_dp)
                        if hasattr(agent, 'perform_eval'):
                            agent.perform_eval(variant, i, wandb_logger, replay_buffer, replay_buffer_iterator, eval_env)

                    if env_budget <= 0 and variant.checkpoint_interval != -1 and i % variant.checkpoint_interval == 0:
                        agent.save_checkpoint(variant.outputdir, i, variant.checkpoint_interval)

            if env_budget > 0:
                # The final collection may stop partway through an action chunk.
                # Finish that batch's normal UTD updates before saving the final model.
                pbar.update(traj['env_steps'])

    if env_budget > 0:
        assert total_env_steps == env_budget
        agent.save_checkpoint(variant.outputdir, i, max(i, 1))
        import json
        from pathlib import Path
        checkpoint = str(Path(variant.outputdir) / f'checkpoint{i}')
        metadata = dict(training_env_steps=total_env_steps, gradient_updates=i,
                        checkpoint=checkpoint, includes_warmup=True,
                        evaluation_env_steps_included=False)
        (Path(variant.outputdir) / 'training_complete.json').write_text(json.dumps(metadata, indent=2) + '\n')
        print('[training_complete] ' + json.dumps(metadata), flush=True)

            
def add_online_data_to_buffer(variant, traj, online_replay_buffer):

    discount_horizon = variant.query_freq
    actions = np.array(traj['actions']) # (T, chunk_size, action_dim )
    episode_len = len(actions)
    rewards = np.array(traj['rewards'])
    masks = np.array(traj['masks'])
    # Decoded pi0 action chunks for the joint agent's action critic (the plain DSRL
    # buffer ignores these extra keys on insert):
    #   decoded_actions = EXECUTED (selected) chunk; flow_actions = steered a_flow.
    decoded_actions = np.array(traj['decoded_actions']) if 'decoded_actions' in traj else None
    flow_actions = np.array(traj['flow_actions']) if 'flow_actions' in traj else None

    for t in range(episode_len):
        obs = traj['observations'][t]
        next_obs = traj['observations'][t + 1]
        # remove batch dimension
        obs = {k: v[0] for k, v in obs.items()}
        next_obs = {k: v[0] for k, v in next_obs.items()}
        if not variant.add_states:
            obs.pop('state', None)
            next_obs.pop('state', None)

        insert_dict = dict(
            observations=obs,
            next_observations=next_obs,
            actions=actions[t],
            next_actions=actions[t + 1] if t < episode_len - 1 else actions[t],
            rewards=rewards[t],
            masks=masks[t],
            discount=variant.discount ** (traj['chunk_env_steps'][t]
                                         if 'chunk_env_steps' in traj else discount_horizon)
        )
        if decoded_actions is not None:
            insert_dict['decoded_actions'] = decoded_actions[t]
            # Same pattern as next_actions above. The executed chunk at t+1 is already
            # computed during collection; storing it is what lets the action critic
            # bootstrap from the deployed policy without recomputing (or maxing over) it.
            insert_dict['next_decoded_actions'] = (decoded_actions[t + 1]
                                                   if t < episode_len - 1 else decoded_actions[t])
        if flow_actions is not None:
            insert_dict['flow_actions'] = flow_actions[t]
            insert_dict['next_flow_actions'] = flow_actions[t + 1] if t < episode_len - 1 else flow_actions[t]
        online_replay_buffer.insert(insert_dict)
    online_replay_buffer.increment_traj_counter()

def collect_traj(variant, agent, env, i, agent_dp=None, env_step_limit=None):
    query_frequency = variant.query_freq
    max_timesteps = variant.max_timesteps
    if env_step_limit is not None:
        if env_step_limit < 1:
            raise ValueError('env_step_limit must be positive')
        max_timesteps = min(max_timesteps, env_step_limit)
    env_max_reward = variant.env_max_reward

    # Whether to ACT with the learned policy (steering + refinement + value selection) or
    # keep collecting with the frozen base pi0.5 on prior noise.
    #
    # `start_online_updates` gates when TRAINING starts; it does not gate when the learned
    # policy is DEPLOYED. Those were the same switch, because the only test was `i == 0`
    # (i is the gradient-step counter, so i>0 means "at least one update has happened").
    # In practice the first update round is len(traj['rewards'])*multi_grad_step = 40*20 =
    # 800 steps, so the refine actor -- randomly initialized, and unlike a bounded residual
    # NOT starting at a_flow -- went live after 800 gradient steps no matter how much
    # warm-up data was collected. That shows up as the early dip: on runs with base success
    # >= 0.3, bc3_m5 loses 0.208 by step 10k where the bounded residrefine loses 0.042,
    # and those two differ in exactly this one thing.
    #
    # `deploy_after` separates the two: keep acting with the base policy (which also keeps
    # the buffer clean) until `i` gradient steps have been taken. deploy_after=0 reproduces
    # the original behaviour exactly (deploy iff i > 0).
    #
    # NOTE this gates DATA COLLECTION only. perform_control_eval still measures the learned
    # policy at every eval, so the curve keeps reporting what the agent has actually learned
    # rather than flat-lining at the base policy during the protected phase.
    _deploy = (i > 0) and (i >= int(variant.get('deploy_after', 0)))

    agent._rng, rng = jax.random.split(agent._rng)
    
    if 'libero' in variant.env:
        obs = env.reset()
    elif 'aloha' in variant.env:
        obs, _ = env.reset()
    
    image_list = [] # for visualization
    rewards = []
    action_list = []
    decoded_action_list = []  # EXECUTED (selected) pi0 action chunk (flattened) -> action critic target
    flow_action_list = []      # steered a_flow = pi0(s,z) (flattened) -> refine input / BC / backup
    obs_list = []

    for t in tqdm(range(max_timesteps)):
        curr_image = obs_to_img(obs, variant)
        
        qpos = obs_to_qpos(obs, variant)

        if variant.add_states:
            obs_dict = {
                'pixels': curr_image[np.newaxis, ..., np.newaxis],
                'state': qpos[np.newaxis, ..., np.newaxis],
            }
        else:
            obs_dict = {
                'pixels': curr_image[np.newaxis, ..., np.newaxis],
            }

        if t % query_frequency == 0:

            assert agent_dp is not None
            # we then use the noise to sample the action from diffusion model
            rng, key = jax.random.split(rng)
            obs_pi_zero = obs_to_pi_zero_input(obs, variant)
            H_pi = variant.pi_action_horizon  # flow horizon: 50 for pi0, 10 for pi05_libero
            if not _deploy:
                # base-policy collection: sample from the standard gaussian prior
                noise = jax.random.normal(key, (1, *agent.action_chunk_shape))
                noise_repeat = jax.numpy.repeat(noise[:, -1:, :], H_pi - noise.shape[1], axis=1)
                noise = jax.numpy.concatenate([noise, noise_repeat], axis=1)
                actions_noise = noise[0, :agent.action_chunk_shape[0], :]
            else:
                # sac agent predicts the noise for diffusion model
                actions_noise = agent.sample_actions(obs_dict)
                actions_noise = np.reshape(actions_noise, agent.action_chunk_shape)
                noise = np.repeat(actions_noise[-1:, :], H_pi - actions_noise.shape[0], axis=0)
                noise = jax.numpy.concatenate([actions_noise, noise], axis=0)[None]
            
            actions = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]
            a_flow_chunk = np.asarray(actions[:query_frequency]).reshape(-1)
            # fsrl_joint_sel: act with value selection (matches LPS sample_actions),
            # so the EXECUTED chunk is the selected one. DSRL has no select_action and
            # just executes the steered flow chunk.
            if _deploy and hasattr(agent, 'select_action'):
                # pass the steering noise z so the flow side is scored by Q_n(s, z).
                a_sel, _ = agent.select_action(obs_dict, a_flow_chunk[None], z=actions_noise[None], return_info=True)
                actions = np.asarray(a_sel).reshape(query_frequency, -1)
            action_list.append(actions_noise)
            flow_action_list.append(a_flow_chunk)
            decoded_action_list.append(np.asarray(actions[:query_frequency]).reshape(-1))
            obs_list.append(obs_dict)
     
        action_t = actions[t % query_frequency]
        if 'libero' in variant.env:
            obs, reward, done, _ = env.step(action_t)
        elif 'aloha' in variant.env:
            obs, reward, terminated, truncated, _ = env.step(action_t)
            done = terminated or truncated
            
        rewards.append(reward)
        image_list.append(curr_image)
        if done:
            break

    # add last observation
    curr_image = obs_to_img(obs, variant)
    qpos = obs_to_qpos(obs, variant)
    obs_dict = {
        'pixels': curr_image[np.newaxis, ..., np.newaxis],
        'state': qpos[np.newaxis, ..., np.newaxis],
    }
    obs_list.append(obs_dict)
    image_list.append(curr_image)
    
    # per episode
    rewards = np.array(rewards)
    episode_return = np.sum(rewards[rewards!=None])
    is_success = (reward == env_max_reward)
    print(f'Rollout Done: {episode_return=}, Success: {is_success}')
    
    
    '''
    We use sparse -1/0 reward to train the SAC agent.
    '''
    if is_success:
        query_steps = len(action_list)
        rewards = np.concatenate([-np.ones(query_steps - 1), [0]])
        masks = np.concatenate([np.ones(query_steps - 1), [0]])
    else:
        query_steps = len(action_list)
        rewards = -np.ones(query_steps)
        masks = np.ones(query_steps)

    result = {
        'observations': obs_list,
        'actions': action_list,
        'decoded_actions': decoded_action_list,
        'flow_actions': flow_action_list,
        'rewards': rewards,
        'masks': masks,
        'is_success': is_success,
        'episode_return': episode_return,
        'images': image_list,
        'env_steps': t + 1
    }
    if env_step_limit is not None:
        # Bootstrap at a budget truncation; only task success zeroes the mask.
        result['chunk_env_steps'] = [min(query_frequency, t + 1 - k * query_frequency)
                                     for k in range(query_steps)]
    return result

def perform_control_eval(agent, env, i, variant, wandb_logger, agent_dp=None):
    query_frequency = variant.query_freq
    print('query frequency', query_frequency)
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward
    episode_returns = []
    highest_rewards = []
    success_rates = []
    episode_lens = []
    refined_fracs = []  # fsrl_joint_sel: fraction of queries where the refined action was selected

    rng = jax.random.PRNGKey(variant.seed+456)

    for rollout_id in range(variant.eval_episodes):
        if 'libero' in variant.env:
            obs = env.reset()
        elif 'aloha' in variant.env:
            obs, _ = env.reset()
            
        image_list = [] # for visualization
        rewards = []
        

        for t in tqdm(range(max_timesteps)):
            curr_image = obs_to_img(obs, variant)

            if t % query_frequency == 0:
                qpos = obs_to_qpos(obs, variant)
                if variant.add_states:
                    obs_dict = {
                        'pixels': curr_image[np.newaxis, ..., np.newaxis],
                        'state': qpos[np.newaxis, ..., np.newaxis],
                    }
                else:
                    obs_dict = {
                        'pixels': curr_image[np.newaxis, ..., np.newaxis],
                    }

                rng, key = jax.random.split(rng)
                assert agent_dp is not None
                
                obs_pi_zero = obs_to_pi_zero_input(obs, variant)
                
                
                H_pi = variant.pi_action_horizon  # 50 for pi0, 10 for pi05_libero
                if i == 0:
                    # for initial evaluation, we sample from standard gaussian noise to evaluate the base policy's performance
                    noise = jax.random.normal(rng, (1, H_pi, 32))
                else:
                    actions_noise = agent.sample_actions(obs_dict)
                    actions_noise = np.reshape(actions_noise, agent.action_chunk_shape)
                    noise = np.repeat(actions_noise[-1:, :], H_pi - actions_noise.shape[0], axis=0)
                    noise = jax.numpy.concatenate([actions_noise, noise], axis=0)[None]
                    
                actions = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]

                # fsrl_joint_sel: deploy-time value selection between the steered
                # flow action chunk and its refinement (DSRL has no select_action,
                # so this is skipped and the plain flow action is executed).
                if i != 0 and hasattr(agent, 'select_action'):
                    a_flow = np.asarray(actions[:query_frequency]).reshape(1, -1)
                    # pass the steering noise z so the flow side is scored by Q_n(s, z).
                    a_sel, frac = agent.select_action(obs_dict, a_flow, z=actions_noise[None], return_info=True)
                    refined_fracs.append(frac)
                    actions = np.asarray(a_sel).reshape(query_frequency, -1)

            action_t = actions[t % query_frequency]
            
            if 'libero' in variant.env:
                obs, reward, done, _ = env.step(action_t)
            elif 'aloha' in variant.env:
                obs, reward, terminated, truncated, _ = env.step(action_t)
                done = terminated or truncated
                
            rewards.append(reward)
            image_list.append(curr_image)
            if done:
                break

        # per episode
        episode_lens.append(t + 1)
        rewards = np.array(rewards)
        episode_return = np.sum(rewards)
        episode_returns.append(episode_return)
        episode_highest_reward = np.max(rewards)
        highest_rewards.append(episode_highest_reward)
        is_success = (reward == env_max_reward)
        success_rates.append(is_success)
                
        print(f'Rollout {rollout_id} : {episode_return=}, Success: {is_success}')
        # Eval videos balloon wandb storage (one per rollout x every eval). Off by default;
        # enable with --log_eval_video 1.
        if getattr(variant, 'log_eval_video', 0):
            video = np.stack(image_list).transpose(0, 3, 1, 2)
            wandb_logger.log({f'eval_video/{rollout_id}': wandb.Video(video, fps=50)}, step=i)


    success_rate = np.mean(np.array(success_rates))
    avg_return = np.mean(episode_returns)
    avg_episode_len = np.mean(episode_lens)
    summary_str = f'\nSuccess rate: {success_rate}\nAverage return: {avg_return}\n\n'
    wandb_logger.log({'evaluation/avg_return': avg_return}, step=i)
    wandb_logger.log({'evaluation/success_rate': success_rate}, step=i)
    wandb_logger.log({'evaluation/avg_episode_len': avg_episode_len}, step=i)
    if len(refined_fracs) > 0:
        wandb_logger.log({'evaluation/select_refined_frac': float(np.mean(refined_fracs))}, step=i)
        # Into summary_str (which is printed) so the analysis scripts can read it from the
        # log file. Pinned at 0 or 1 means deploy-time selection is a dead component.
        summary_str += f'Select refined frac: {float(np.mean(refined_fracs)):.4f}\n'
    for r in range(env_max_reward+1):
        more_or_equal_r = (np.array(highest_rewards) >= r).sum()
        more_or_equal_r_rate = more_or_equal_r / variant.eval_episodes
        wandb_logger.log({f'evaluation/Reward >= {r}': more_or_equal_r_rate}, step=i)
        summary_str += f'Reward >= {r}: {more_or_equal_r}/{variant.eval_episodes} = {more_or_equal_r_rate*100}%\n'

    print(summary_str)

def make_multiple_value_reward_visulizations(agent, variant, i, replay_buffer, wandb_logger):
    trajs = replay_buffer.get_random_trajs(3)
    images = agent.make_value_reward_visulization(variant, trajs)
    wandb_logger.log({'reward_value_images': wandb.Image(images)}, step=i)
  
