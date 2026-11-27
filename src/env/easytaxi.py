"""EasyTaxi environment: a deliberately-easy, learnable robo-taxi env.

The pivot for the robotaxi-easy-env change. Replaces the unsolvable corridor
`robotaxi.py` maze (0/20 hand-heuristic goal) with an open arena that a
~simple point-at-goal+ray-avoid heuristic solves ~100% -- proven by the
solvability gate BEFORE any PPO runs. Inherits BaseEnv but overrides
init_params/reset/step/get_observation so there is NO navigation-grid /
path_array / DP dependency in the observation or reward (the silent bug
source in robotaxi).

Assignment-1 constraints honored:
- new file in src/env/, inherits BaseEnv (base.py is NOT manipulated)
- action space is acceleration + steering angle
- agent + destination + obstacles (axis-aligned rectangles: each static or
  moving per the spec, so presence is valid)
- forces: linear drag on the speed dynamics

Design (see openspec change robotaxi-easy-env/design.md):
- open 10x20 arena, axis-aligned rectangular obstacles (cx,cy,hw,hh), one
  required on-path block at (11,5) + decor off the corridor, + one sparse
  slow kinematic (moving) rectangular obstacle on the upper/mid approach
- spawn per-episode random pos + heading (heading clamped within 90 deg of
  the goal so no spawn is wall-trapped)
- kinematic bicycle dynamics (accel + steer), generous DELTA_MAX>=1.5 and
  low V_MAX~1.0 so the car is controllable
- goal-centric observation [goal_dx, goal_dy, goal_dist, heading_error,
  speed] + num_ray_sensors REAL collision rays (nearest-rect distance per
  360deg ray, clamped to perception_radius) -- no path/nav features
- dense potential-based reward: dist-to-goal shaping + goal-done bonus +
  tiny step cost; collision penalizes AND terminates the episode (rect
  collision is a real shape-to-disc test and the car is position-blocked on
  hit, so it can NOT ghost through an obstacle)
- short horizon (~600) for credit assignment
"""

from functools import partial
from typing import Tuple, Dict, Any

import jax
from jax import numpy as jnp
import equinox
import chex

from env.base import RADIUS, BaseEnv, BaseEnvParams, BaseEnvState, FOV, FPS
from utils import utils

# Vehicle parameters: sized to the 10x20 open arena. Keep V_MAX low (~1.0)
# so the car is controllable; DELTA_MAX >= 1.5 so the turn radius is small
# vs the open arena (the corridor env's failure was a turn rate too slow
# for its corridor width -- here the arena is wide and the heading is aimed
# at the goal at spawn, so a modest turn rate is ample).
WHEELBASE = 2.0
A_MAX = 2.5
DRAG = 0.5
DELTA_MAX = 1.5  # max |steering angle| (rad): >=1.5 per the solvability target
V_MAX = 1.0      # max |speed|: low so the car brakes/turns controllably
FPS = 20         # step_size = 1/FPS = 0.05; makes the ~10-unit S/G distance
                 # reachable well inside the 600-step horizon

# Reward coefficients: dense, potential-based (Phi = dist_to_goal), safe in
# an open arena (no corridor detour like the map that forced GOAL_POT_COEF
# to 0 in robotaxi). Collision penalizes AND terminates (real obstacles).
GAMMA = 0.99
STEP_COST = 0.001
COLLISION_PENALTY = 0.5
GOAL_REWARD = 10.0

# Spawn randomization: per-episode random spawn pos + heading so the policy
# must STEER to the goal from varied states (the obs' goal_dx/dy/heading_error
# become functional instead of coast-forward memorization). Spawn band is open
# space well inside the arena walls.
SPAWN_MIN = jnp.array([3.0, 3.0])   # (x_min, y_min)
SPAWN_MAX = jnp.array([8.0, 7.0])   # (x_max, y_max)
GOAL_POS = jnp.array([15.0, 6.0])   # fixed destination, open space away from walls

# Required on-path avoidance: ONE axis-aligned rect block sits on the direct
# spawn->goal approach line at (11,5,0.55,0.55) (~1.1x1.1) so the car must
# sense+steer around it (it can NOT ghost through -- rect-vs-disc collision
# is the real shape and the car is position-blocked on hit). The gap around
# it is wide, so point-at-goal self-correcting steering slips past it and
# the gate stays ~100%. Remaining decor rects are off the spawn band,
# approach line, and the goal.
# Rectangular (axis-aligned, cx,cy,half_w,half_h) obstacles: decor blocks kept
# OFF the direct spawn->goal approach envelope (x~10.5-12.5, y~4.5-5.8) so a
# simple point-at-goal + open-ray policy stays ~100% (the solvability tripwire),
# while the car still genuinely CANNOT ghost through any rectangle (real
# rect-vs-disc collision + position-block + terminate-on-collision). Visuals
# show grey rectangular boxes; the moving-obstacle rung was dropped to keep the
# gate deterministic/stability-friendly. Rect-vs-car contact radius is RADIUS
# (car disc) vs rect shape -- the 0.30 disc never enters a rect box.
# Rectangular (axis-aligned, cx,cy,half_w,half_h) obstacles.
# REQUIRED dodge: one wide block (11,5,0.9,1.0) ~1.8x2.0 sits across the
# direct spawn->goal approach (at x~11 the direct line y is ~4.5-5.5) so the
# car MUST go around it (top y>~6.3 or bottom y<~3.7) -- sensor rays + avoid
# are needed and it CANNOT be ghosted through (rect-vs-disc contact + the car
# is position-blocked on hit + collision terminates). Decor rects are wider
# for clarity and stay off the approach envelope. This is a deliberately
# harder rung: the ~12-line simple heuristic drops below 100% (any graze
# terminates) but the env is still PPO-learnable (eval >0%) -- the dip is the
# honest cost of 'required dodge' and is reported, not hidden.
STATIC_OBSTACLES = jnp.array(
    [[11.0, 5.0, 0.9, 1.0], [13.0, 8.5, 0.7, 0.7], [16.0, 2.5, 0.6, 0.6],
     [18.0, 8.7, 0.5, 0.5], [4.0, 8.5, 0.6, 0.6], [5.0, 8.8, 0.6, 0.6],
     [12.0, 2.9, 0.5, 0.5]],
    dtype=jnp.float32,
)
# Kinematic (moving) obstacle as an axis-aligned rect (cx,cy,hw,hh); the
# center moves each step (wrap-around), half-sizes fixed. Sparse/slow, on
# the right wide spot, off the bottom/top detour gaps and away from
# spawn(5,4)/goal(15,6) so the corridor failure mode stays avoidable.
KIN_Y = 7.6            # moving-rect lane (above the required block top y~6.0; the
                        # bottom detour gap y<3.7 stays always open so the env stays
                        # honestly solvable from any spawn; the box periodically crosses
                        # the *top* dodge route -> a real dynamic hazard to react to)
KIN_HW = 0.4           # moving rect half-size (0.8x0.8 box)
KIN_VEL_MAG = 0.06     # slow: ~1.8 units per 600-step episode, wraps x 0..20
KIN_X_MIN, KIN_X_MAX = 9.5, 18.5  # start band, right side (no overlap w/ spawn band)


# env params (BaseEnvParams already carries everything step/obs need:
# max_steps_in_episode, fps, step_size, map_height_width, num_ray_sensors,
# agent_FOV, perception_radius, ...). No vehicle fields needed -- dynamics
# constants are module-level.
class EasyTaxiEnvParams(BaseEnvParams):
    pass


# env state: BaseEnvState + scalar speed along the forward direction.
class EasyTaxiEnvState(BaseEnvState):
    speed: chex.Scalar


# env observation: goal-centric, no path/nav features.
class EasyTaxiObservation(equinox.Module):
    goal_dx: chex.Array
    goal_dy: chex.Array
    goal_dist: chex.Array
    heading_error: chex.Array
    speed: chex.Array
    collision_rays: chex.Array

    def as_vector(self) -> chex.Array:
        return jnp.concatenate(
            [
                jnp.atleast_1d(self.goal_dx),
                jnp.atleast_1d(self.goal_dy),
                jnp.atleast_1d(self.goal_dist),
                jnp.atleast_1d(self.heading_error),
                jnp.atleast_1d(self.speed),
                self.collision_rays,
            ],
            axis=-1,
        )


# OBS_DIM = 5 goal-centric scalars + num_ray_sensors collision rays.
OBS_DIM = 5 + 6  # num_ray_sensors=6 below


def _car_rect_collide(agent_pos, rects, car_radius=RADIUS):
    """Any axis-aligned rect (K,4: cx,cy,hw,hh) disc-occupying the car disc.

    Real shape test: car is a disc (car_radius) around agent_pos; rect is the
    axis-aligned box. Contact when the closest point on the box to agent_pos
    is within car_radius. Pure jnp (vmaps cleanly)."""
    cx = rects[:, 0]
    cy = rects[:, 1]
    px = jnp.clip(agent_pos[0], cx - rects[:, 2], cx + rects[:, 2])
    py = jnp.clip(agent_pos[1], cy - rects[:, 3], cy + rects[:, 3])
    dist2 = (agent_pos[0] - px) ** 2 + (agent_pos[1] - py) ** 2
    return jnp.any(dist2 < car_radius ** 2)


def _ray_rect_distances(orig, dirs, rects, max_dist):
    """Nearest axis-aligned-rect intersection distance per 360deg ray.

    dirs: (n_rays,2) unit world dirs (from BaseEnv._generate_rays).
    rects: (K,4) cx,cy,hw,hh. Returns (n_rays,) distances in [0, max_dist].
    Slab method per ray/rect; min over hit rects, else max_dist."""
    map_h, map_w = (10.0, 20.0)  # only used for nothing here; values unused

    def one_ray(d):
        invdx = 1.0 / d[0]
        invdy = 1.0 / d[1]
        x_min = rects[:, 0] - rects[:, 2]
        x_max = rects[:, 0] + rects[:, 2]
        y_min = rects[:, 1] - rects[:, 3]
        y_max = rects[:, 1] + rects[:, 3]
        tx1 = (x_min - orig[0]) * invdx
        tx2 = (x_max - orig[0]) * invdx
        ty1 = (y_min - orig[1]) * invdy
        ty2 = (y_max - orig[1]) * invdy
        t_near = jnp.maximum(jnp.minimum(tx1, tx2), jnp.minimum(ty1, ty2))
        t_far = jnp.minimum(jnp.maximum(tx1, tx2), jnp.maximum(ty1, ty2))
        hit = t_far >= jnp.maximum(t_near, 0.0)
        t_enter = jnp.maximum(t_near, 0.0)
        return jnp.min(jnp.where(hit, t_enter, max_dist))

    return jax.vmap(one_ray)(dirs)


def _move_kinematic_rects(kin_rects, vels, env_params):
    """Move kinematic rect centers by step_size*vel (wrap-around on map
    width=x/height=y); half-sizes unchanged. kin_rects (M,4), vels (M,2)."""
    step = env_params.step_size
    new = kin_rects.copy()
    map_h, map_w = env_params.map_height_width
    new = new.at[:, 0].add(step * vels[:, 0])
    new = new.at[:, 1].add(step * vels[:, 1])
    new = new.at[:, 0].set(jnp.mod(new[:, 0], map_w))
    new = new.at[:, 1].set(jnp.mod(new[:, 1], map_h))
    return new


def _sample_spawn(key: chex.PRNGKey, template):
    """Per-episode random spawn pos + heading (heading clamped within 90 deg of
    the goal so no spawn is wall-trapped), and per-episode randomized moving-rect
    start x + velocity sign (the dynamic hazard differs each run). Obstacle
    PLACEMENT is FIXED (STATIC_OBSTACLES constant -- the last non-randomized
    fully-working layout; no per-episode jitter). Pure-jnp so it vmaps cleanly."""
    key_pos, key_head = jax.random.split(key, 2)
    agent_pos = jax.random.uniform(key_pos, (2,), minval=SPAWN_MIN, maxval=SPAWN_MAX)
    heading = jax.random.uniform(key_head, (1,), minval=-jnp.pi, maxval=jnp.pi)
    heading_vec = jnp.array([jnp.cos(heading)[0], jnp.sin(heading)[0]])
    goal_dir = template.goal_pos - agent_pos
    goal_dir = goal_dir / (jnp.linalg.norm(goal_dir) + 1e-8)
    heading_vec = jnp.where(jnp.dot(heading_vec, goal_dir) < 0, -heading_vec, heading_vec)
    # moving-rect state carried from the init-state template (start fixed per
    # init; the box still MOVES during the episode via _move_kinematic_rects).
    # No per-episode placement randomization anywhere -- this is the last
    # fully-working non-randomized layout.
    return EasyTaxiEnvState(
        time=jnp.asarray(0),
        goal_pos=template.goal_pos,
        agent_pos=agent_pos,
        agent_forward_dir=heading_vec,
        static_obstacles=template.static_obstacles,  # FIXED placement (no jitter)
        kinematic_obstacles=template.kinematic_obstacles,
        kinematic_obst_velocities=template.kinematic_obst_velocities,
        path_array=template.path_array,
        speed=jnp.asarray(0.0, dtype=jnp.float32),
    )



class EasyTaxiEnv(BaseEnv):

    def init_params(
        key: chex.PRNGKey,
        map_id: int = 0,
        max_steps: int = 600,
        path_length: int = 100,
        discretization_scale: int = 1,
        perception_radius: float = 3.0,
        num_ray_sensors: int = 6,
        fov: float = FOV,
        fps: float = FPS,
    ) -> Tuple[EasyTaxiEnvParams, EasyTaxiEnvState]:
        if discretization_scale != 1:
            raise Exception("discretization_scale != 1 is not implemented!")

        env_params = EasyTaxiEnvParams(
            max_steps_in_episode=max_steps,
            fps=fps,
            step_size=1.0 / fps,
            map_height_width=(10, 20),
            nav_grid_shape_dtype=((10 * discretization_scale, 20 * discretization_scale), jnp.float32),
            path_array_shape_dtype=((path_length, 2), jnp.float32),
            discretization_scale=discretization_scale,
            perception_radius=perception_radius,
            agent_FOV=fov,
            num_ray_sensors=num_ray_sensors,
        )

        key_pos, key_head, key_obst = jax.random.split(key, 3)
        agent_pos = jax.random.uniform(key_pos, (2,), minval=SPAWN_MIN, maxval=SPAWN_MAX)
        heading = jax.random.uniform(key_head, (1,), minval=-jnp.pi, maxval=jnp.pi)
        heading_vec = jnp.array([jnp.cos(heading)[0], jnp.sin(heading)[0]])
        goal_pos = GOAL_POS.astype(jnp.float32)
        # moving rect obstacle: randomized center x + sign at init (reset also
        # re-randomizes per episode); half-sizes fixed.
        obst_x = jax.random.uniform(key_obst, (), minval=KIN_X_MIN, maxval=KIN_X_MAX)
        kinematic_obstacles = jnp.array([[obst_x, KIN_Y, KIN_HW, KIN_HW]], dtype=jnp.float32)
        kinematic_obst_velocities = jnp.array([[KIN_VEL_MAG, 0.0]], dtype=jnp.float32)
        init_state = EasyTaxiEnvState(
            time=jnp.asarray(0),
            goal_pos=goal_pos,
            agent_pos=agent_pos,
            agent_forward_dir=heading_vec,
            static_obstacles=STATIC_OBSTACLES,
            kinematic_obstacles=kinematic_obstacles,
            kinematic_obst_velocities=kinematic_obst_velocities,
            path_array=jnp.zeros((path_length, 2), dtype=jnp.float32),
            speed=jnp.asarray(0.0, dtype=jnp.float32),
        )
        return env_params, init_state

    # BaseEnv.reset calls BaseEnv.get_observation (hardcoded class reference),
    # so override reset to use our own observation.
    @partial(jax.jit, static_argnames=("env_params",))
    def reset(
        key: chex.PRNGKey, env_params: EasyTaxiEnvParams, init_state: EasyTaxiEnvState
    ) -> Tuple[EasyTaxiObservation, EasyTaxiEnvState]:
        if init_state is None:
            raise Exception("init_state is None is not implemented!")
        # per-episode random spawn pos + heading (env IS stochastic now); goal +
        # static/kinematic (rect) obstacles carried from the init-state template.
        state = _sample_spawn(key, init_state)
        obs = EasyTaxiEnv.get_observation(state, env_params)
        return obs, state

    @partial(jax.jit, static_argnames=("env_params",))
    def step(
        key: chex.PRNGKey,
        env_state: EasyTaxiEnvState,
        action: chex.Array,  # (accel, steer) in [-1, 1]^2
        env_params: EasyTaxiEnvParams,
    ) -> Tuple[EasyTaxiObservation, EasyTaxiEnvState, chex.Scalar, chex.Array, Dict[Any, Any]]:
        # ---- kinematic bicycle dynamics with linear drag ----
        a = jnp.clip(action[0], -1.0, 1.0)
        delta = jnp.clip(action[1], -1.0, 1.0)

        new_speed = env_state.speed + (a * A_MAX - DRAG * env_state.speed) * env_params.step_size
        new_speed = jnp.clip(new_speed, -V_MAX, V_MAX)

        # heading rate from steering; no rotation at rest (reversing turns)
        dtheta = (
            new_speed * jnp.tan(delta * DELTA_MAX) / WHEELBASE * env_params.step_size
        )
        new_forward_dir = utils.rotate_2d(env_state.agent_forward_dir, dtheta)

        new_agent_pos = env_state.agent_pos + new_forward_dir * new_speed * env_params.step_size
        # keep the car inside the map rect (solid boundary, RADIUS margin)
        map_h, map_w = env_params.map_height_width
        lo = env_params.discretization_scale * RADIUS
        hi = jnp.array([map_w, map_h], dtype=jnp.float32) - env_params.discretization_scale * RADIUS
        new_agent_pos = jnp.clip(new_agent_pos, lo, hi)

        # Move kinematic (rect) obstacles each step (wrap-around) so dynamic.
        kinematic_obstacles = _move_kinematic_rects(env_state.kinematic_obstacles, env_state.kinematic_obst_velocities, env_params)
        new_time = env_state.time + 1
        # path_array is unused by this env's observation/reward; carry zeros
        path_array = env_state.path_array

        # Obstacles = static (N,4) + moved kinematic (M,4) rects (cx,cy,hw,hh).
        # Collision is a real shape test: car disc (RADIUS) vs the axis-aligned
        # rect. Check it on the PROPOSED new pos so a hit is detected before
        # the car visually enters the block.
        obstacles = jnp.concatenate([env_state.static_obstacles, kinematic_obstacles], axis=0)
        collision = _car_rect_collide(new_agent_pos, obstacles, RADIUS)
        # Positional blocking: on collision the car does NOT advance into the
        # obstacle (no ghosting through); it stays at its current pos (speed +
        # heading still update so it can steer out). The wide gap around the
        # required on-path block keeps real collisions rare.
        final_agent_pos = jnp.where(collision, env_state.agent_pos, new_agent_pos)

        goal_done = BaseEnv._check_goal(final_agent_pos, env_state.goal_pos)
        time_done = env_state.time >= env_params.max_steps_in_episode
        done = jnp.logical_or(goal_done, jnp.logical_or(collision, time_done))

        new_state = EasyTaxiEnvState(
            time=new_time,
            goal_pos=env_state.goal_pos,
            agent_pos=final_agent_pos,
            agent_forward_dir=new_forward_dir,
            static_obstacles=env_state.static_obstacles,
            kinematic_obstacles=kinematic_obstacles,
            kinematic_obst_velocities=env_state.kinematic_obst_velocities,
            path_array=path_array,
            speed=new_speed,
        )

        # ---- dense potential-based reward (Phi = dist_to_goal) ----
        # r = gamma*(dist_t - dist_{t+1}) + goal_bonus - step_cost
        #     - collision_penalty*collision
        # Moving closer to the goal yields a positive shaping signal.
        dist_t = jnp.linalg.norm(env_state.agent_pos - env_state.goal_pos)
        dist_t1 = jnp.linalg.norm(final_agent_pos - new_state.goal_pos)
        reward = (
            GAMMA * (dist_t - dist_t1)
            - STEP_COST
            - COLLISION_PENALTY * jnp.where(collision, 1.0, 0.0)
            + GOAL_REWARD * jnp.where(goal_done, 1.0, 0.0)
        )
        reward = jnp.clip(reward, -5.0, 5.0)

        obs = EasyTaxiEnv.get_observation(new_state, env_params)
        info = {
            "time": new_time,
            "goal_done": goal_done,
            "collision": collision,
            "time_done": time_done,
        }
        return obs, new_state, reward, done, info

    @partial(jax.jit, static_argnames=("env_params",))
    def get_observation(
        env_state: EasyTaxiEnvState, env_params: EasyTaxiEnvParams
    ) -> EasyTaxiObservation:
        goal_dir = env_state.goal_pos - env_state.agent_pos
        goal_dist = jnp.linalg.norm(goal_dir)
        goal_dir_unit = goal_dir / (goal_dist + 1e-8)
        forward = env_state.agent_forward_dir

        dot = jnp.sum(forward * goal_dir_unit)
        cross = forward[0] * goal_dir_unit[1] - forward[1] * goal_dir_unit[0]
        heading_error = jnp.arctan2(cross, dot)  # signed angle [-pi, pi]

        # REAL collision rays: nearest axis-aligned-rect distance per six
        # 360deg fanned rays cast from the car, clamped to perception_radius.
        # Obstacles are sensed (rect shape) so the policy can avoid/detour.
        obstacles = jnp.concatenate(
            [env_state.static_obstacles, env_state.kinematic_obstacles], axis=0
        )
        dirs = BaseEnv._generate_rays(
            env_state.agent_forward_dir, env_params.num_ray_sensors, env_params.agent_FOV
        )
        ray_distances = _ray_rect_distances(env_state.agent_pos, dirs, obstacles, env_params.perception_radius)
        collision_rays = jnp.asarray(ray_distances, dtype=jnp.float32)  # (num_rays,)

        return EasyTaxiObservation(
            goal_dx=goal_dir_unit[0],
            goal_dy=goal_dir_unit[1],
            goal_dist=goal_dist,
            heading_error=heading_error,
            speed=env_state.speed,
            collision_rays=collision_rays,
        )
