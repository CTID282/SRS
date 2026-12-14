import argparse
import sys
from examples.train_sim import main
from jaxrl2.utils.launch_util import parse_training_args


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', default=42, help='Random seed.', type=int)
    parser.add_argument('--launch_group_id', default='', help='group id used to group runs on wandb.')
    parser.add_argument('--eval_episodes', default=10,help='Number of episodes used for evaluation.', type=int)
    parser.add_argument('--env', default='libero', help='name of environment')
    parser.add_argument('--task_suite_name', default='libero_90', help='LIBERO task suite (libero_90/libero_10/libero_goal/libero_spatial/libero_object).')
    parser.add_argument('--task_id', default=57, help='task index within the chosen LIBERO suite.', type=int)
    parser.add_argument('--log_interval', default=1000, help='Logging interval.', type=int)
    parser.add_argument('--eval_interval', default=5000, help='Eval interval.', type=int)
    parser.add_argument('--checkpoint_interval', default=-1, help='checkpoint interval.', type=int)
    parser.add_argument('--batch_size', default=16, help='Mini batch size.', type=int)
    parser.add_argument('--max_steps', default=int(1e6), help='Number of training steps.', type=int)
    parser.add_argument('--max_env_steps', default=0, type=int,
                        help='If positive, stop after exactly this many training env.step calls, including warmup; overrides gradient max_steps.')
    parser.add_argument('--add_states', default=1, help='whether to add low-dim states to the obervations', type=int)
    parser.add_argument('--wandb_project', default='cql_sim_online', help='wandb project')
    parser.add_argument('--start_online_updates', default=1000, help='number of steps to collect before starting online updates', type=int)
    parser.add_argument('--algorithm', default='pixel_sac', help='type of algorithm')
    parser.add_argument('--prefix', default='', help='prefix to use for wandb')
    parser.add_argument('--suffix', default='', help='suffix to use for wandb')
    parser.add_argument('--multi_grad_step', default=1, help='Number of graident steps to take per environment step, aka UTD', type=int)
    parser.add_argument('--resize_image', default=-1, help='the size of image if need resizing', type=int)
    parser.add_argument('--query_freq', default=-1, help='query frequency', type=int)
    # fsrl_joint_sel (pixel_sac_joint) options; ignored by the plain pixel_sac (DSRL) baseline.
    parser.add_argument('--bc_alpha', default=1.0, help='BC anchor weight pulling the refined action toward the flow action.', type=float)
    parser.add_argument('--value_select', default=1, help='deploy-time value selection between flow and refined action.', type=int)
    parser.add_argument('--eval_only', default=0, help='Run only the step-0 base pi0 evaluation and exit (no training).', type=int)
    # pixel_sac_joint refine-actor form: 0 = full output + BC anchor (default), 1 = bounded
    # residual a_flow + refine_scale*tanh(delta) (use with --bc_alpha 0 for a pure residual).
    parser.add_argument('--wandb_job_type', default='DSRL_pi0', help='wandb job_type tag (to separate method variants).')
    parser.add_argument('--residual', default=0, help='pixel_sac_joint: use a bounded residual refine actor.', type=int)
    parser.add_argument('--stochastic_refine', default=0, help='pixel_sac_joint: stochastic (SAC, entropy) refine actor.', type=int)
    parser.add_argument('--redq_subset', default=2, help='REDQ subset size M for --critic_reduction redq (min over M random critics).', type=int)
    parser.add_argument('--refine_scale', default=0.1, help='residual bound magnitude (only used if --residual 1).', type=float)
    # --- Adaptive anchor + pessimistic refinement. All default to exact no-ops, so
    #     omitting them reproduces the bc3_m5 / residrefine runs unchanged. ---
    parser.add_argument('--anchor_kappa', default=0.0, type=float,
                        help='state-dependent BC anchor: 0 = uniform (current), 1 = fully '
                             'proportional to critic-ensemble disagreement. Mean anchor '
                             'strength is preserved at any kappa, so this reallocates the '
                             'deviation budget without changing its total.')
    parser.add_argument('--anchor_target', default=-1.0, type=float,
                        help='Lagrangian target for the mean |a_ref - a_flow| deviation. '
                             '<0 (default) keeps the fixed --bc_alpha. Set e.g. 0.1 to grant '
                             "the same average budget as residrefine's refine_scale bound.")
    parser.add_argument('--anchor_alpha_lr', default=3e-4, type=float,
                        help='learning rate for the Lagrangian anchor weight.')
    parser.add_argument('--anchor_alpha_max', default=100.0, type=float,
                        help='clip on the Lagrangian anchor weight (anti-windup).')
    parser.add_argument('--refine_pessimism', default=0.0, type=float,
                        help='refine actor maximizes mean(Q) - beta*std(Q) over the critic '
                             'ensemble. 0 = plain mean (current).')
    parser.add_argument('--refine_lr', default=-1.0, type=float,
                        help='learning rate for the REFINE ACTOR. <0 (default) keeps the '
                             'historical behaviour of reusing --critic_lr (3e-4), which is a '
                             'seam between the DSRL half (actor_lr 1e-4) and the LPS half '
                             '(one lr for everything), not a tuned choice. Set 1e-4 to put '
                             'it on the latent actor\'s schedule.')
    parser.add_argument('--refine_identity_init', default=0, type=int,
                        help='parameterise the refine actor as a_flow + zero-init MLP, so '
                             'a_ref == a_flow exactly at step 0. Same reachable set as the '
                             'default full-output form (no bound), but abstention becomes '
                             'the resting state instead of something to learn. 0 = original.')
    parser.add_argument('--target_select', default=0, type=int,
                        help='make the VALUE TARGETS evaluate the deployed (selected) policy '
                             'instead of the refined-unselected one. 0 = original. '
                             '1 = exact deploy rule at s+1 (Q_a_tgt vs Q_n at the stored z+1). '
                             '2 = same selection scored by the target action critic on both '
                             'sides (no Q_n inside a TD target). '
                             '3 = SARSA on the stored EXECUTED next action: consistent with '
                             'deployment, no max-over-candidates bias, but off-policy. '
                             'Also switches the noise-critic aliasing target from '
                             'Q_a(s, a_flow) to the executed/selected action.')
    parser.add_argument('--no_alias', default=0, type=int,
                        help='ABLATION. Train the noise critic Q_n by its own reward TD (the '
                             'original DSRL objective) instead of regressing it onto '
                             'Q_a(s, a_flow). 0 = the method as published (aliased). '
                             'Aliasing is what puts Q_n and Q_a on a COMMON SCALE, which is '
                             'what makes the deploy-time comparison Q_a(s, a_ref) >= Q_n(s, z) '
                             'a comparison of two values of the same thing; with --no_alias 1 '
                             'the two heads are fit to different targets by different rules '
                             '(Q_n gets a target network and an entropy-free SAC backup, Q_a '
                             'keeps its own), so the gate compares numbers on unrelated scales '
                             'and is expected to saturate near 0 or 1. Read the SELECTION '
                             'FRACTION, not just the success rate. Pair with --value_select 1.')
    parser.add_argument('--deploy_after', default=0, type=int,
                        help='keep COLLECTING with the frozen base pi0.5 (prior noise, no '
                             'steering, no refinement, no value selection) until this many '
                             'gradient steps have been taken. --start_online_updates gates '
                             'when training starts; this gates when the learned policy goes '
                             'live, which was previously fixed at 800 steps. 0 = original '
                             'behaviour. Evaluation is unaffected.')
    parser.add_argument('--log_eval_video', default=0, help='log per-rollout eval videos to wandb (0=off, saves a lot of wandb storage).', type=int)

    train_args_dict = dict(
        actor_lr=1e-4,
        critic_lr= 3e-4,
        temp_lr=3e-4,
        hidden_dims= (128, 128, 128),
        cnn_features= (32, 32, 32, 32),
        cnn_strides= (2, 1, 1, 1),
        cnn_padding= 'VALID',
        latent_dim= 50,
        discount= 0.999,
        tau= 0.005,
        critic_reduction = 'mean',
        dropout_rate=0.0,
        aug_next=1,
        use_bottleneck=True,
        encoder_type='small',
        encoder_norm='group',
        use_spatial_softmax=True,
        softmax_temperature=-1,
        target_entropy='auto',
        num_qs=10,
        action_magnitude=1.0,
        num_cameras=1,
        )

    variant, args = parse_training_args(train_args_dict, parser)
    print(variant)
    main(variant)
    sys.exit()
    
