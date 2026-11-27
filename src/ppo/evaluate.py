"""Evaluate a trained PPO policy (assignment 2, Deliverable 2).

Runs N episodes per map with the single-map env (deterministic mean action by
default), tallies goal / collision / timeout outcomes into a per-map success
table, and renders an mp4 of one episode per map.

Works for both the deliverable easy env and the legacy robotaxi env (env
selector + observation dimension come from the env module, so the seam's new
OBS_DIM is honored).

CPU (fast, no GPU needed for evaluation):
    JAX_PLATFORMS=cpu PYTHONPATH=src .venv/bin/python -m ppo.evaluate \
        --env easy --checkpoint out/ppo/ckpt_final --out-dir out/eval
"""

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import nnx

from ppo.policy import SquashedGaussianPolicy
from train_ppo import load_ckpt, ValueNN  # load_ckpt restores policy+value

ACTION_DIM = 2
EPISODES = 20


def env_meta(name: str):
    """Return (env_cls, obs_dim, default_max_steps) for a named env."""
    if name == "easy":
        import env.easytaxi as easy_mod

        return easy_mod.EasyTaxiEnv, easy_mod.OBS_DIM, 600
    else:
        import env.robotaxi as rmod

        return rmod.RobotaxiEnv, rmod.OBS_DIM, 1200


def load_policy(env_name: str, checkpoint_path):
    """Restore the policy (and value) from a PPO orbax checkpoint."""
    env_cls, obs_dim, _ = env_meta(env_name)
    cp = ocp.StandardCheckpointer()
    policy = SquashedGaussianPolicy(obs_dim, ACTION_DIM, nnx.Rngs(0))
    value = ValueNN(obs_dim, nnx.Rngs(0))
    policy, value, step = load_ckpt(cp, checkpoint_path, policy, value, obs_dim)
    print(f"loaded policy from {checkpoint_path} (step {step}, obs_dim {obs_dim})")
    return policy, value


def action_from_policy(policy, obs_vec, key, deterministic=True):
    """Map a (1, obs_dim) obs to a (2,) action."""
    mu, std = policy(obs_vec)
    if deterministic:
        return jnp.tanh(mu)[0]
    key, sub = jax.random.split(key)
    z = jax.random.normal(sub, mu.shape)
    return jnp.tanh(mu + std * z)[0]


def eval_episode(env_cls, policy, map_id, key, max_steps, deterministic=True):
    """Run one episode; returns (goal, collision, timeout)."""
    params, state = env_cls.init_params(key, map_id, max_steps, 100, fps=15)
    obs, state = env_cls.reset(key, params, state)
    done = False
    for _ in range(max_steps):
        key, sub = jax.random.split(key)
        action = action_from_policy(policy, obs.as_vector()[None, :], sub, deterministic)
        obs, state, reward, done, info = env_cls.step(key, state, action, params)
        if bool(done):
            break
    goal = bool(info.get("goal_done", False))
    # easy env: collision is penalty-only (no reset), so treat hit-wall as
    # timeout only if the goal was never reached; robotaxi keeps collision_done
    coll = bool(info.get("collision_done", False)) or bool(info.get("collision", False))
    timeout = not (goal or coll)
    return goal, coll, timeout


def evaluate(env_cls, policy, episodes=EPISODES, maps=(0, 1, 2), deterministic=True, seed=0, max_steps=None):
    """Per-map goal / collision / timeout tallies over `episodes` episodes."""
    results = {}
    lines = ["# PPO policy evaluation", ""]
    steps = max_steps if max_steps is not None else 400
    for map_id in maps:
        goals = colls = timeouts = 0
        for ep in range(episodes):
            key = jax.random.PRNGKey(seed + map_id * 10_000 + ep)
            g, c, t = eval_episode(env_cls, policy, map_id, key, steps, deterministic=deterministic)
            goals += int(g)
            colls += int(c)
            timeouts += int(t)
        results[map_id] = (goals, colls, timeouts)
        rate = 100.0 * goals / episodes
        print(f"map {map_id}: goal={goals} collision={colls} timeout={timeouts} ({rate:.0f}% success)")
        lines.append(f"- map {map_id}: {goals}/{episodes} goal ({rate:.0f}%), {colls} collisions, {timeouts} timeouts")
    return results, lines


def draw_easy_frame(state, env_params, size=(400, 800)):
    """Software-render an easy-env episode frame: arena, out-of-bounds inner edge,
    static + moving obstacles, goal (green), car (red + heading ray)."""
    import numpy as np

    h, w = size
    img = np.full((h, w, 3), 238, dtype=np.uint8)
    map_h = int(env_params.map_height_width[0])
    map_w = int(env_params.map_height_width[1])
    sx = w / map_w
    sy = h / map_h
    r_px = max(3, int(0.30 * min(sx, sy)))

    def to_px_col_row(pos):
        # world (x, y) -> image (col=x*sx, row=y*sy)
        return int(pos[0] * sx), int(pos[1] * sy)

    rr, cc = np.ogrid[:h, :w]

    def circle(px_col, px_row, radius, color):
        m = (rr - px_row) ** 2 + (cc - px_col) ** 2 <= radius ** 2
        img[m] = color

    # playable inner boundary (the 0.30 clamp margin the car cannot cross):
    # this IS the visible "out of bounds" edge.
    lo = 0.30
    c0, c1 = int(lo * sx), int((map_w - lo) * sx)
    r0, r1 = int(lo * sy), int((map_h - lo) * sy)
    edge_grey = (150, 150, 150)

    def hline(row, c0_, c1_, color):
        if 0 <= row < h:
            img[row, max(0, c0_):min(w, c1_ + 1)] = color

    def vline(col, r0_, r1_, color):
        if 0 <= col < w:
            img[max(0, r0_):min(h, r1_ + 1), col] = color

    hline(r0, c0, c1, edge_grey); hline(r1, c0, c1, edge_grey)
    vline(c0, r0, r1, edge_grey); vline(c1, r0, r1, edge_grey)

    def rectf(cx, cy, hw, hh, color):
        # axis-aligned world rect (center cx,cy, half-w hw, half-h hh)
        c_l = int((cx - hw) * sx); c_r = int((cx + hw) * sx)
        r_t = int((cy - hh) * sy); r_b = int((cy + hh) * sy)
        c_l = max(0, c_l); c_r = min(w - 1, c_r)
        r_t = max(0, r_t); r_b = min(h - 1, r_b)
        if c_l <= c_r and r_t <= r_b:
            img[r_t:r_b + 1, c_l:c_r + 1] = color

    # static obstacles (grey boxes) -- on-path block + decor
    for o in np.asarray(state.static_obstacles):
        rectf(float(o[0]), float(o[1]), float(o[2]), float(o[3]), (150, 150, 150))
    # kinematic (moving) obstacle (orange box)
    for o in np.asarray(state.kinematic_obstacles):
        rectf(float(o[0]), float(o[1]), float(o[2]), float(o[3]), (224, 140, 40))

    # goal (big green ring + center)
    g_col, g_row = to_px_col_row(state.goal_pos)
    circle(g_col, g_row, int(r_px * 2.0), (50, 190, 60))
    circle(g_col, g_row, max(2, int(r_px * 0.6)), (240, 255, 240))

    # agent (red disc + heading ray)
    a_col, a_row = to_px_col_row(state.agent_pos)
    circle(a_col, a_row, int(r_px * 1.5), (210, 60, 60))
    fwd = np.asarray(state.agent_forward_dir, dtype=float)
    ln = int(2.2 * r_px)
    for t in np.linspace(0, 1, 14):
        y = int(a_row + fwd[1] * ln * t)
        x = int(a_col + fwd[0] * ln * t)
        if 0 <= y < h and 0 <= x < w:
            img[y, x] = (40, 40, 40)

    # arena outer outline
    img[0, :] = img[-1, :] = img[:, 0] = img[:, -1] = (120, 120, 120)
    return img


def record_easy_video(policy, map_id, key, path, max_steps=400, deterministic=True):
    """Render an easy-env episode to mp4 with the software renderer."""
    import numpy as np
    import imageio

    env_cls, obs_dim, _ = env_meta("easy")
    params, state = env_cls.init_params(key, map_id, max_steps, 100, fps=15)
    obs, state = env_cls.reset(key, params, state)
    frames = []
    for _ in range(max_steps):
        frames.append(draw_easy_frame(state, params))
        key, sub = jax.random.split(key)
        action = action_from_policy(policy, obs.as_vector()[None, :], sub, deterministic)
        obs, state, reward, done, info = env_cls.step(key, state, action, params)
        if bool(done):
            break
    frames = np.asarray(frames)
    imageio.mimwrite(str(path), frames, fps=20, codec="libx264", quality=8)
    print(f"video: {path} ({len(frames)} frames)")
    return path


def record_robotaxi_video(policy, map_id, key, path, max_steps=400, deterministic=True):
    """Render one robotaxi episode to an mp4 using the pygame frontend."""
    from env.robotaxi import RobotaxiEnv
    from utils.renderer import PygameFrontend

    params, state = RobotaxiEnv.init_params(key, map_id, 1200, 100, fps=15)
    obs, state = RobotaxiEnv.reset(key, params, state)
    holder = {"obs": obs, "key": key}

    class _SteppingEnv:
        def reset(self, k, params, st):
            o, s = RobotaxiEnv.reset(k, params, st)
            holder["obs"] = o
            return o, s

        def step(self, k, st, action, params):
            o, s, r, d, i = RobotaxiEnv.step(k, st, action, params)
            holder["obs"] = o
            return o, s, r, d, i

    def agent_fn(state):
        key, sub = jax.random.split(holder["key"])
        holder["key"] = key
        return action_from_policy(policy, holder["obs"].as_vector()[None, :], sub, deterministic)

    front = PygameFrontend(
        _SteppingEnv(), params, state,
        eval_mode=True, agent_fn=agent_fn,
        record_mode=True, record_path=path, record_max_steps=max_steps,
    )
    front.run()
    print(f"video: {path}")
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=str, default="easy", choices=["easy", "robotaxi"])
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="out/eval")
    p.add_argument("--episodes", type=int, default=EPISODES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of the deterministic mean")
    p.add_argument("--no-video", action="store_true")
    a = p.parse_args()

    out_dir = Path(a.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    deterministic = not a.stochastic
    env_cls, obs_dim, default_max = env_meta(a.env)
    max_steps_eval = 1200 if a.env == "robotaxi" else 400

    policy, _ = load_policy(a.env, a.checkpoint)
    maps = (0, 1, 2) if a.env == "robotaxi" else (0,)
    results, lines = evaluate(
        env_cls, policy, episodes=a.episodes, maps=maps, deterministic=deterministic, seed=a.seed, max_steps=max_steps_eval
    )

    md = out_dir / "ppo_eval_results.md"
    with open(md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {md}")

    if not a.no_video:
        record = record_robotaxi_video if a.env == "robotaxi" else record_easy_video
        for map_id in maps:
            key = jax.random.PRNGKey(a.seed + map_id * 10_000)
            record(policy, map_id, key, str(out_dir / f"ppo_eval_map{map_id}.mp4"), deterministic=deterministic)


if __name__ == "__main__":
    main()
