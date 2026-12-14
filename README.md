# SRS: Steer–Refine–Select for π0.5

SRS improves a frozen π0.5 vision-language-action policy with online reinforcement
learning, without updating the VLA weights. At every action chunk it

1. **Steers** — an actor picks the latent noise fed to π0.5's flow-matching head,
2. **Refines** — a BC-anchored actor proposes a corrected version of the resulting action chunk,
3. **Selects** — a learned critic executes whichever of the two chunks it values higher.

Pretrained per-task checkpoints: [CTID282/srs-pi05-libero](https://huggingface.co/CTID282/srs-pi05-libero).

## Results (LIBERO-90, 50 episodes per task)

| task | base success | SRS success | base steps | SRS steps |
|---|---|---|---|---|
| 0 | 0.02 | 1.00 | 108.0 | 84.0 |
| 22 | 1.00 | 1.00 | 225.1 | 60.3 |
| 26 | 0.16 | 0.90 | 228.1 | 78.6 |
| 29 | 0.50 | 0.84 | 145.5 | 101.1 |
| 59 | 0.34 | 0.98 | 229.2 | 88.9 |
| **mean** | **0.404** | **0.944** | **205.2** | **82.0** |

Steps = mean control steps of successful episodes.

## Setup

Linux, NVIDIA GPU (≥ 20 GB), Python 3.11.

```bash
git clone --recurse-submodules <this repo> SRS && cd SRS
bash setup.sh
source .venv/bin/activate
```

The π0.5 checkpoint (`gs://openpi-assets/checkpoints/pi05_libero`, ~12 GB) and the
PaliGemma tokenizer are downloaded on first use into `openpi/`
(override with `OPENPI_DATA_HOME`).

## Inference / evaluation

```bash
huggingface-cli download CTID282/srs-pi05-libero --local-dir models
python scripts/evaluate.py --models models --gpu 0                 # SRS, all 5 tasks
python scripts/evaluate.py --models models --methods base srs --tasks 0 --episodes 10
```

Per-task results are written to `eval_results/` with a summary in `eval_results/results.csv`.
Results can differ slightly across GPUs and numerical kernels.

The inference loop is in `scripts/evaluate.py` (`worker`): every 10 control steps,
`agent.sample_actions` gives the steering noise, π0.5 decodes it into an action chunk,
and `agent.select_action` refines the chunk and chooses between the two.

## Training

```bash
python scripts/train.py --task 0 --gpu 0        # 50,000 environment steps, seed 0
```

The checkpoint, `train.log` and `record.json` are written to `runs/task_000_s0/`.
Hyperparameters of the released checkpoints are listed in `scripts/train.py`.
W&B logging runs in offline mode unless `WANDB_MODE` is set.

## Layout

```
jaxrl2/       RL agents; SRS is jaxrl2/agents/pixel_sac/pixel_sac_joint_learner.py
examples/     training loop and LIBERO environment wrappers
scripts/      train.py, evaluate.py
openpi/       π0.5 (submodule)
LIBERO/       simulator and benchmark (submodule)
```

## Acknowledgements

This code builds on [DSRL for π0](https://github.com/nakamotoo/dsrl_pi0) (MIT) and
[jaxrl2](https://github.com/ikostrikov/jaxrl2) (MIT), and uses
[openpi](https://github.com/Physical-Intelligence/openpi) (Apache 2.0) and
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (MIT).

## License

MIT — see [LICENSE](LICENSE).
