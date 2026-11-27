"""PPO training entry point for the robotaxi agent (assignment 2).

Rolls out a tanh-squashed Gaussian policy over the batched multi-map env,
computes GAE advantages, and runs clipped-surrogate PPO updates (design
decision 4). Optionally warm-starts the policy from a BC checkpoint. Logs
metrics to a CSV and saves orbax checkpoints (no wandb).

Local CPU smoke (validates the pipeline end-to-end at tiny scale):
    JAX_PLATFORMS=cpu PYTHONPATH=src .venv/bin/python src/train_ppo.py --smoke

Full run (Kaggle T4):
    PYTHONPATH=src .venv/bin/python src/train_ppo.py \
        --total-steps 10000000 --bc-checkpoint <bc_ckpt_dir> --out-dir out
"""

import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from flax import nnx

from ppo.policy import SquashedGaussianPolicy, no_running_stats
from ppo.value import ValueNN
from ppo.ppo import compute_advantage_and_target, train_step

ACTION_DIM = 2
DEFAULT_ENV = "easy"  # robotaxi-easy-env pivot: the open-arena easy env is the deliverable

# ---- default hyperparameters (design decision 4) ----
NUM_ENVS = 512
UNROLL = 64
EPOCHS = 4
MINIBATCH = 256
POLICY_LR = 1e-4
VALUE_LR = 3e-4
MAX_GRAD_NORM = 1.0
MAX_STEPS = 1200
PATH_LENGTH = 100
SEED = 0
CKPT_EVERY = 200_000        # env steps between checkpoint saves
LOG_EVERY = 1                # log a CSV row every PPO update


def build_policy_and_value(obs_dim, rngs):
    policy = SquashedGaussianPolicy(obs_dim, ACTION_DIM, rngs)
    value = ValueNN(obs_dim, rngs)
    return policy, value


def build_optimizers(policy, value):
    # optimize all learned variables except the running-stats normalizer
    # (computed statistics, updated manually each update)
    policy_opt = nnx.Optimizer(
        policy, optax.chain(optax.clip_by_global_norm(MAX_GRAD_NORM), optax.adam(POLICY_LR)),
        wrt=no_running_stats,
    )
    value_opt = nnx.Optimizer(
        value, optax.chain(optax.clip_by_global_norm(MAX_GRAD_NORM), optax.adam(VALUE_LR)),
        wrt=no_running_stats,
    )
    return policy_opt, value_opt


# ---- orbax checkpointing (policy + value) ----
def _wait_commit(path, timeout_s=30.0):
    """Wait for orbax's background commit thread to finalize the checkpoint.

    ``StandardCheckpointer.save`` returns before the commit lands (it runs on a
    background thread); if the process exits first, the commit is lost. Polling
    for orbax's ``commit_success.txt`` marker keeps the save durable and
    effectively synchronous.
    """
    marker = Path(path) / "commit_success.txt"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if marker.exists():
            return True
        time.sleep(0.05)
    print(f"  warning: checkpoint commit marker not found at {path}")
    return False


def _policy_state(obs_dim):
    return nnx.split(SquashedGaussianPolicy(obs_dim, ACTION_DIM, nnx.Rngs(0)))[1]


def _value_state(obs_dim):
    return nnx.split(ValueNN(obs_dim, nnx.Rngs(0)))[1]


def save_ckpt(checkpointer, path, policy, value, step):
    """Save policy + value params (orbax), waiting for the commit to land."""
    _, p_state = nnx.split(policy)
    _, v_state = nnx.split(value)
    checkpointer.save(path, {"policy": p_state, "value": v_state, "step": jnp.asarray(step)}, force=True)
    _wait_commit(path)


def load_ckpt(checkpointer, path, policy, value, obs_dim):
    """Restore policy+value into the given modules; returns (policy, value, step)."""
    path = str(Path(path).resolve())
    p_graphdef, _ = nnx.split(policy)
    v_graphdef, _ = nnx.split(value)
    ap = _policy_state(obs_dim)
    av = _value_state(obs_dim)
    restored = checkpointer.restore(path, {"policy": ap, "value": av, "step": jnp.asarray(0)})
    policy = nnx.merge(p_graphdef, restored["policy"])
    value = nnx.merge(v_graphdef, restored["value"])
    return policy, value, int(restored["step"])


def load_bc(checkpointer, path, policy, obs_dim):
    """Warm-start only the policy from a BC checkpoint ({"policy": state})."""
    path = str(Path(path).resolve())
    p_graphdef, _ = nnx.split(policy)
    ap = _policy_state(obs_dim)
    restored = checkpointer.restore(path, {"policy": ap})
    return nnx.merge(p_graphdef, restored["policy"])


def train(args):
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpointer = ocp.StandardCheckpointer()
    rng = jax.random.PRNGKey(args.seed)

    # -- env selection (robotaxi-easy-env seam: the easy env is the deliverable) --
    if args.env == "easy":
        from ppo.batched_easy_env import BatchedEnv, reset, step, OBS_DIM, DEFAULT_MAX_STEPS
    else:
        from ppo.batched_env import BatchedEnv, reset, step, OBS_DIM, DEFAULT_MAX_STEPS
    obs_dim = OBS_DIM
    max_steps = args.max_steps if args.max_steps is not None else DEFAULT_MAX_STEPS
    path_length = args.path_length

    env = BatchedEnv(args.num_envs, max_steps, path_length)
    N = env.num_envs

    rng, p_rng, v_rng = jax.random.split(rng, 3)
    policy, value = build_policy_and_value(obs_dim, nnx.Rngs(args.seed))
    policy_opt, value_opt = build_optimizers(policy, value)

    if args.bc_checkpoint:
        policy = load_bc(checkpointer, args.bc_checkpoint, policy, obs_dim)
        print(f"warm-started policy from BC checkpoint: {args.bc_checkpoint}")

    # resume: continue from a prior PPO checkpoint (policy + value + step). The
    # unroll buffer restarts fresh; this lets a long run be split across
    # Kaggle notebook cells (each under the ~15 min per-cell limit).
    start_iter = args.start_iter
    if args.resume:
        policy, value, resumed_step = load_ckpt(checkpointer, args.resume, policy, value, obs_dim)
        if start_iter == 0:
            start_iter = resumed_step // N
        print(f"resumed from {args.resume} at step {resumed_step} (iter {start_iter})")

    csv_path = out_dir / "metrics.csv"
    resume_csv = args.resume is not None and csv_path.exists()
    csv_file = open(csv_path, "a" if resume_csv else "w", newline="")
    writer = csv.writer(csv_file)
    if not resume_csv:
        writer.writerow(["step", "iteration", "mean_reward", "policy_loss", "value_loss", "entropy"])

    state = reset(env, rng)
    traj_obs = [state.obs]
    actions, rewards, dones = [], [], []

    total_env_iters = args.total_steps // N
    print(f"training: N={N} iters {start_iter + 1}..{total_env_iters} "
          f"unroll={args.unroll} epochs={args.epochs} minibatch={args.minibatch}")

    entropy_last = 0.0
    for i in range(start_iter + 1, total_env_iters + 1):
        rng, subkey = jax.random.split(rng)
        action, raw, log_prob = policy.sample_action(state.obs, subkey)
        actions.append((action, raw, log_prob))
        state, reward, done = step(env, state, action)
        rewards.append(reward)
        dones.append(done)
        traj_obs.append(state.obs)

        if i % args.unroll != 0:
            continue

        # ---- build the (B, T) batch from the last `unroll` transitions ----
        # traj_obs has T+1 entries (includes the bootstrap next-obs); rewards/
        # dones have T. GAE consumes the full (B, T+1) obs and returns (B, T).
        B, T = N, args.unroll
        obs_all = jnp.stack(traj_obs, axis=1)                # (B, T+1, obs_dim)
        obs_act = obs_all[:, :-1]                            # (B, T, obs_dim) obs at action time
        rew_T = jnp.stack(rewards, axis=1)                   # (B, T)
        done_T = jnp.stack(dones, axis=1)                    # (B, T)
        raw_T = jnp.stack([a[1] for a in actions], axis=1).reshape(B * T, -1)
        old_lp_T = jnp.stack([a[2] for a in actions], axis=1).reshape(B * T, 1)

        advantages, targets = compute_advantage_and_target(value, obs_all, rew_T * args.reward_scale, done_T)

        batch = {
            "obs": obs_act.reshape(B * T, -1),
            "raw_actions": raw_T,
            "old_log_probs": old_lp_T,
            "advantages": advantages.reshape(B * T, 1),
            "target_values": targets.reshape(B * T, 1),
        }

        # ---- PPO epochs over minibatches ----
        p_loss = v_loss = 0.0
        for _ in range(args.epochs):
            rng, perm_key = jax.random.split(rng)
            for start in range(0, B * T, args.minibatch):
                idx = jax.random.permutation(perm_key, B * T)[start:start + args.minibatch]
                mb = jax.tree.map(lambda x: x[idx], batch)
                p_loss, v_loss = train_step(mb, policy, value, policy_opt, value_opt, jax.random.split(rng)[1])
        policy.running_stats.update(batch["obs"])
        value.running_stats.update(batch["obs"])

        step_count = i * N
        mean_reward = float(jnp.mean(rew_T))
        # log the actual entropy of the last minibatch (not a stale 0.0)
        ent_key = jax.random.fold_in(rng, i)
        try:
            entropy_last = float(entropy_of(policy, mb["obs"], ent_key))
        except Exception:
            entropy_last = float(jnp.mean(policy.entropy(*policy(mb["obs"]), ent_key)))
        writer.writerow([step_count, i, f"{mean_reward:.5f}", f"{float(p_loss):.5f}",
                         f"{float(v_loss):.5f}", f"{entropy_last:.5f}"])
        csv_file.flush()
        print(f"  iter {i}/{total_env_iters} step {step_count} "
              f"mean_reward {mean_reward:.4f} p_loss {float(p_loss):.4f} v_loss {float(v_loss):.4f}")

        if step_count % args.ckpt_every < N * args.unroll:
            save_ckpt(checkpointer, str(out_dir / "ckpt"), policy, value, step_count)

        # keep only the last state for the next unroll
        traj_obs = traj_obs[-1:]
        actions, rewards, dones = [], [], []

    # final checkpoint
    save_ckpt(checkpointer, str(out_dir / "ckpt_final"), policy, value, total_env_iters * N)
    csv_file.close()
    print(f"done. metrics: {csv_path}\nfinal checkpoint: {out_dir / 'ckpt_final'}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=str, default=DEFAULT_ENV, choices=["easy", "robotaxi"],
                   help="environment to train: 'easy' (open-arena deliverable) or 'robotaxi' (legacy corridor)")
    p.add_argument("--smoke", action="store_true", help="tiny local-CPU config to validate the pipeline")
    p.add_argument("--total-steps", type=int, default=10_000_000)
    p.add_argument("--num-envs", type=int, default=NUM_ENVS)
    p.add_argument("--unroll", type=int, default=UNROLL)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--minibatch", type=int, default=MINIBATCH)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out-dir", type=str, default="out/ppo")
    p.add_argument("--bc-checkpoint", type=str, default=None)
    p.add_argument("--reward-scale", type=float, default=1.0,
                   help="multiply the env reward by this before computing advantages/targets")
    p.add_argument("--resume", type=str, default=None,
                   help="PPO checkpoint to resume from (loads policy+value+step)")
    p.add_argument("--start-iter", type=int, default=0,
                   help="env-iteration to start from (with --resume; 0 = derive from checkpoint)")
    p.add_argument("--ckpt-every", type=int, default=CKPT_EVERY)
    p.add_argument("--max-steps", type=int, default=None,
                   help="episode horizon (default: env-specific; easy=400, robotaxi=1200)")
    p.add_argument("--path-length", type=int, default=PATH_LENGTH)
    a = p.parse_args()
    if a.smoke:
        a.num_envs = 48
        a.unroll = 32
        a.epochs = 2
        a.minibatch = 128
        a.total_steps = 48 * 192          # 192 env-iters -> 6 PPO updates
        a.ckpt_every = 48 * 64
        if a.out_dir == "out/ppo":
            a.out_dir = "out/ppo_smoke"
    return a


if __name__ == "__main__":
    train(parse_args())
