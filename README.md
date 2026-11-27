# IAEML Assignment — Robo-Taxi Environment + PPO

Course project for **IAEML** (Intelligent Autonomous & Embodied Machine Learning),
Innopolis University.

The repository contains a 2D robo-taxi environment ("variant B", an open arena
with a static required-dodge block and one slow moving rectangle) and a
tanh-squashed Gaussian policy trained with PPO that drives the car from a
random spawn to the goal while avoiding the obstacles.

## Reports

| Report | PDF | TeX | Plain text |
|---|---|---|---|
| Assignment 1 — Environment | [Assignment 1 Report.pdf](Assignment%201%20Report.pdf) | [tex](Assignment%201%20Report.tex) | [txt](Assignment%201%20Report.txt) |
| Assignment 2 — PPO | [Assignment 2 Report.pdf](Assignment%202%20Report.pdf) | [tex](Assignment%202%20Report.tex) | [txt](Assignment%202%20Report.txt) |

## Videos

The policy (~400k training steps) solving episodes of the environment.
`rect_dodge.mp4` is the canonical solved episode cited in the reports
(179 frames); the `rect_seed*.mp4` clips are individual evaluation runs.

| Solved episode (canonical) | Eval seed 2 | Eval seed 3 |
|---|---|---|
| <img src="https://raw.githubusercontent.com/S1norin/IAEML-assignment/submissions/videos/rect_dodge.mp4" width="320"> | <img src="https://raw.githubusercontent.com/S1norin/IAEML-assignment/submissions/videos/rect_seed2.mp4" width="320"> | <img src="https://raw.githubusercontent.com/S1norin/IAEML-assignment/submissions/videos/rect_seed3.mp4" width="320"> |

<details>
<summary>More evaluation runs (click to expand)</summary>

| Eval seed 5 | Eval seed 7 | Eval seed 11 | Eval seed 13 |
|---|---|---|---|
| <img src="https://raw.githubusercontent.com/S1norin/IAEML-assignment/submissions/videos/rect_seed5.mp4" width="320"> | <img src="https://raw.githubusercontent.com/S1norin/IAEML-assignment/submissions/videos/rect_seed7.mp4" width="320"> | <img src="https://raw.githubusercontent.com/S1norin/IAEML-assignment/submissions/videos/rect_seed11.mp4" width="320"> | <img src="https://raw.githubusercontent.com/S1norin/IAEML-assignment/submissions/videos/rect_seed13.mp4" width="320"> |

</details>

The trained checkpoint and the original video locations are described in
[WHERE_ARE_CKPT_AND_VIDEO.txt](WHERE_ARE_CKPT_AND_VIDEO.txt)
(`out/ppo_B_final/ckpt_final`, `out/canon_rect/rect_dodge.mp4`).

## Reproducibility

Requires Python 3.11+ and the pinned dependencies:

```bash
pip install -r requirements.txt
```

All commands below assume you are in the repository root.

### 1. Solvability gate (no training)

Before any RL, a simple point-at-goal heuristic verifies that the environment
is solvable:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=src python src/scripts/gate_heuristic.py \
    --episodes 60 --threshold 0.98 --max-steps 600
```

On the required-dodge rung the honest heuristic rate is visibly below 100%
(any graze terminates the episode). That is an expected signal that the rung
is genuinely harder than a ~12-line policy, not a bug; learnability is proven
by PPO reaching a >0% success rate in evaluation.

### 2. Train the PPO policy

The submitted checkpoint was produced with ~400k environment steps:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=src python src/train_ppo.py \
    --total-steps 400000 --out-dir out/ppo_B
```

A tiny CPU smoke test validates the whole pipeline in a few seconds:

```bash
JAX_PLATFORMS=cpu PYTHONPATH=src python src/train_ppo.py --smoke
```

Outputs: `out/ppo_B/ckpt_final` (policy + value network, orbax) and
`out/ppo_B/metrics.csv` (per-update losses and reward).

### 3. Evaluate

```bash
JAX_PLATFORMS=cpu PYTHONPATH=src python -m ppo.evaluate \
    --env easy --checkpoint out/ppo_B/ckpt_final --out-dir out/eval \
    --episodes 20
```

Writes a per-map goal / collision / timeout table
(`out/eval/ppo_eval_results.md`) and one mp4 per map.

## Environment

`src/env/easytaxi.py` (`EasyTaxiEnv`, inherits `BaseEnv`):

- 10×20 open arena, kinematic bicycle dynamics (acceleration + steering,
  drag, `V_MAX=1.0`, `DELTA_MAX=1.5`).
- Per-episode random spawn position and heading (heading within 90° of the
  goal); fixed goal at (15, 6).
- Obstacles are axis-aligned rectangles: one required on-path block at
  (11, 5, 0.9, 1.0) that the car must go around, off-path decor blocks, and
  one slow kinematic rectangle (lane y=7.6, wrap-around in x).
- Collision is a real rect-vs-disc test: the car is position-blocked and the
  episode terminates.
- Observation (dim 11): goal-centric scalars `[dx, dy, dist, heading_error,
  speed]` + 6 collision ray distances.
- Reward: potential-based distance-to-goal shaping + goal bonus (10.0) −
  step cost (0.001) − collision penalty (0.5).

## PPO

`src/ppo/` + `src/train_ppo.py`:

- tanh-squashed Gaussian policy (2 actions: acceleration, steering) and a
  separate value network (`ppo/policy.py`, `ppo/value.py`);
- 512 parallel environment instances vmap-ed in
  `ppo/batched_easy_env.py`, PPO terminal-step (1-done) masking;
- GAE advantages + clipped surrogate objective with entropy bonus
  (`ppo/ppo.py`);
- orbax checkpoints every 200k steps and at the end
  (`src/train_ppo.py`).

## Project layout

```
src/env/base.py               BaseEnv: params/state structs, jitted step contract
src/env/easytaxi.py           EasyTaxiEnv: the deliverable environment
src/ppo/policy.py             tanh-squashed Gaussian policy (+ running stats)
src/ppo/value.py              value network
src/ppo/ppo.py                GAE + clipped-surrogate PPO update
src/ppo/batched_easy_env.py   vmap-ed multi-instance env wrapper
src/ppo/evaluate.py           per-map evaluation table + episode videos
src/train_ppo.py              training entry point (CLI)
src/scripts/gate_heuristic.py solvability gate (heuristic reach rate)
requirements.txt              pinned dependencies
videos/                       recorded episodes of the trained policy
```
