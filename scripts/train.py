#!/usr/bin/env python3
"""Train SRS on one LIBERO-90 task on top of the frozen pi0.5 policy.

Example:
    python scripts/train.py --task 0 --gpu 0

Training stops after --env-steps environment steps (50,000 for the released
checkpoints). The final checkpoint, train.log and record.json are written to
<output>/task_XXX_sY/.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from common import ROOT, atomic_json, child_env

# Hyperparameters of the released checkpoints. Everything else uses the
# defaults in examples/launch_train_sim.py.
SRS_ARGS = [
    "--algorithm", "pixel_sac_joint", "--env", "libero", "--task_suite_name", "libero_90",
    "--bc_alpha", "3", "--value_select", "1",
    "--batch_size", "256", "--discount", "0.999", "--max_steps", "100000",
    "--eval_interval", "10000", "--log_interval", "500", "--eval_episodes", "10",
    "--multi_grad_step", "20", "--start_online_updates", "500",
    "--resize_image", "64", "--action_magnitude", "1.0", "--query_freq", "10",
    "--hidden_dims", "128", "--num_cameras", "2",
    "--critic_reduction", "redq", "--redq_subset", "5",
    "--checkpoint_interval", "100000",
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=int, required=True, help="LIBERO-90 task id (0..89)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env-steps", type=int, default=50000, help="training budget in environment steps")
    p.add_argument("--gpu", default="0")
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    p.add_argument("--dry-run", action="store_true", help="print the command and exit")
    args = p.parse_args()
    if not 0 <= args.task <= 89 or args.env_steps < 1:
        p.error("task must be 0..89 and env-steps positive")

    name = f"task_{args.task:03d}_s{args.seed}"
    run_dir = (args.output / name).resolve()
    cmd = [sys.executable, "examples/launch_train_sim.py", *SRS_ARGS,
           "--task_id", str(args.task), "--seed", str(args.seed),
           "--max_env_steps", str(args.env_steps),
           "--prefix", name, "--wandb_project", "srs"]
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    env = child_env(args.gpu, run_dir)
    env["EXP"] = str(run_dir)
    env.setdefault("WANDB_MODE", "offline")
    log_path = run_dir / "train.log"
    with log_path.open("w") as log:
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL).returncode
    if code:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-20:])
        raise SystemExit(f"Training failed (exit {code}); see {log_path}\n{tail}")

    out_dirs = [line.split("writing to output dir", 1)[1].strip()
                for line in log_path.read_text(errors="replace").splitlines()
                if line.startswith("writing to output dir")]
    done = json.loads((Path(out_dirs[-1]) / "training_complete.json").read_text())
    record = dict(task_id=args.task, seed=args.seed, method="srs", algorithm="pixel_sac_joint",
                  training_env_steps=done["training_env_steps"],
                  learned_modules=["actor", "critic", "refine_actor", "action_critic"],
                  base_policy="gs://openpi-assets/checkpoints/pi05_libero",
                  num_cameras=2, query_freq=10,
                  checkpoint=done["checkpoint"], log=str(log_path))
    atomic_json(run_dir / "record.json", record)
    print(f"Saved checkpoint: {done['checkpoint']}", flush=True)


if __name__ == "__main__":
    main()
