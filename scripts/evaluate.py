#!/usr/bin/env python3
"""Evaluate SRS checkpoints (and optionally the frozen pi0.5 base) on LIBERO-90.

Expects the Hugging Face layout:
    <models>/task_XXX/checkpoint/   <models>/task_XXX/train.log

Example:
    huggingface-cli download CTID282/srs-pi05-libero --local-dir models
    python scripts/evaluate.py --models models --gpu 0

Protocol: official LIBERO-90 initial states 0..episodes-1, seed 2026+episode,
up to 400 control steps after 10 settling steps, success checked every step.
"""
import argparse
import ast
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from common import ROOT, atomic_json, child_env

QUERY_FREQ = 10  # actions executed per pi0.5 call
ACTION_DIM = 7
NOISE_SHAPE = (1, 10, 32)  # pi0.5 action horizon x latent action dim


def load_agent(task_dir):
    import numpy as np
    from examples.train_sim import DummyEnv
    from jaxrl2.utils.general_utils import AttrDict, add_batch_dim
    from jaxrl2.agents.pixel_sac.pixel_sac_joint_learner import PixelSACJointLearner

    log = (task_dir / "train.log").read_text(errors="replace")
    v = AttrDict(ast.literal_eval(re.search(r"^\{'seed':.*\}$", log, re.M)[0]))
    dummy = DummyEnv(v)
    kw = dict(v.train_kwargs, redq_subset_size=v.redq_subset)
    agent = PixelSACJointLearner(
        0, add_batch_dim(dummy.observation_space.sample()), add_batch_dim(dummy.action_space.sample()),
        decoded_actions=np.zeros((1, QUERY_FREQ * ACTION_DIM), np.float32),
        bc_alpha=v.bc_alpha, value_select=bool(v.value_select), residual=bool(v.residual),
        refine_scale=v.refine_scale, stochastic_refine=bool(v.stochastic_refine), **kw)
    agent.restore_checkpoint(str((task_dir / "checkpoint").resolve()))
    return agent, v


def worker(args):
    import numpy as np
    import jax
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    from libero.libero import benchmark
    from examples.train_sim import _get_libero_env
    from examples.train_utils_sim import obs_to_img, obs_to_qpos, obs_to_pi_zero_input
    from jaxrl2.utils.general_utils import AttrDict
    from openpi.training import config
    from openpi.policies import policy_config
    from openpi.shared import download

    suite = benchmark.get_benchmark_dict()["libero_90"]()
    policy = policy_config.create_trained_policy(
        config.get_config("pi05_libero"),
        download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero"))

    for task_id in args.tasks:
        for method in args.methods:
            out = args.output / f"{method}_task_{task_id:03d}.json"
            if out.exists():
                print(f"[skip] {out} exists", flush=True)
                continue
            task = suite.get_task(task_id)
            init_states = suite.get_task_init_states(task_id)
            agent = None
            v = AttrDict(dict(env="libero", resize_image=64, num_cameras=2, add_states=1,
                              query_freq=QUERY_FREQ))
            if method == "srs":
                agent, v = load_agent(args.models / f"task_{task_id:03d}")
            v.task_description = task.language
            env, _ = _get_libero_env(task, 256, args.seed)
            episodes = []
            try:
                for ep in range(args.episodes):
                    seed = args.seed + ep
                    np.random.seed(seed)
                    env.seed(seed)
                    env.reset()
                    obs = env.set_init_state(np.asarray(init_states[ep]))
                    for _ in range(args.settle_steps):  # not counted
                        obs, _, _, _ = env.step([0., 0., 0., 0., 0., 0., -1.])
                    rng = jax.random.PRNGKey(seed)
                    if agent is not None:
                        agent._rng = jax.random.PRNGKey(seed)
                    success, steps = False, 0
                    for step in range(args.horizon):
                        if step % QUERY_FREQ == 0:
                            if agent is None:
                                # Base pi0.5: standard Gaussian noise.
                                rng, key = jax.random.split(rng)
                                noise = jax.random.normal(key, NOISE_SHAPE)
                            else:
                                # Steer: the actor picks the latent noise.
                                o = dict(pixels=obs_to_img(obs, v)[None, ..., None],
                                         state=obs_to_qpos(obs, v)[None, ..., None])
                                z = np.asarray(agent.sample_actions(o)).reshape(1, NOISE_SHAPE[2])
                                noise = np.repeat(z[None], NOISE_SHAPE[1], axis=1)
                            chunk = np.asarray(policy.infer(obs_to_pi_zero_input(obs, v),
                                                            noise=noise)["actions"])[:QUERY_FREQ]
                            if agent is not None:
                                # Refine + select between the flow chunk and the refined chunk.
                                a = agent.select_action(o, chunk.reshape(1, -1), z=z[None])
                                chunk = np.asarray(a).reshape(QUERY_FREQ, ACTION_DIM)
                        obs, _, done, _ = env.step(np.asarray(chunk[step % QUERY_FREQ], dtype=float))
                        steps += 1
                        success = bool(env.check_success())
                        if success or done:
                            break
                    episodes.append(dict(episode=ep, success=success, steps=steps))
                    print(f"[episode] {method} task={task_id} {ep + 1}/{args.episodes} "
                          f"success={success} steps={steps}", flush=True)
            finally:
                env.close()
            atomic_json(out, dict(task_id=task_id, task_name=task.name, method=method,
                                  episodes=episodes))


def summarize(args):
    rows = []
    for f in sorted(args.output.glob("*_task_*.json")):
        r = json.loads(f.read_text())
        eps = r["episodes"]
        ok = [e["steps"] for e in eps if e["success"]]
        rows.append(dict(method=r["method"], task_id=r["task_id"], task_name=r["task_name"],
                         episodes=len(eps), success_rate=len(ok) / len(eps),
                         completion_steps=sum(ok) / len(ok) if ok else float("nan")))
    if not rows:
        return
    with (args.output / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'method':8s} {'task':>4s} {'success':>8s} {'steps':>7s}")
    for r in rows:
        print(f"{r['method']:8s} {r['task_id']:4d} {r['success_rate']:8.2f} {r['completion_steps']:7.1f}")
    for m in dict.fromkeys(r["method"] for r in rows):
        sel = [r for r in rows if r["method"] == m]
        print(f"{m:8s} mean {sum(r['success_rate'] for r in sel) / len(sel):8.3f}")
    print(f"\nSaved {args.output / 'results.csv'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--tasks", nargs="+", type=int, default=None,
                   help="default: every task_XXX folder under --models")
    p.add_argument("--methods", nargs="+", choices=["srs", "base"], default=["srs"])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--settle-steps", type=int, default=10)
    p.add_argument("--gpu", default="0")
    p.add_argument("--output", type=Path, default=ROOT / "eval_results")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    args.models, args.output = args.models.resolve(), args.output.resolve()
    if args.tasks is None:
        args.tasks = sorted(int(d.name[5:]) for d in args.models.glob("task_*") if d.is_dir())
        if not args.tasks:
            p.error(f"no task_XXX folders under {args.models}")
    if not 1 <= args.episodes <= 50:
        p.error("episodes must be 1..50 (LIBERO provides 50 initial states)")

    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    env = child_env(args.gpu, args.output)
    code = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
                          cwd=ROOT, env=env, stdin=subprocess.DEVNULL).returncode
    summarize(args)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
