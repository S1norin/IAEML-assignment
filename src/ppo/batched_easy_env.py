"""Batched multi-instance easy-taxi env for PPO (assignment 2, robotaxi-easy-env seam).

Brax-style wrapper around `EasyTaxiEnv` mirroring `ppo/batched_env.py` but for
the open-arena easy env. Steps N envs in parallel by vmap-ing the un-batched
`EasyTaxiEnv.step` over a batch of `(state, env_params)` pairs (env_params is
static per sub-batch, identical across all easy instances since the arena is
map-independent). Auto-resets terminated envs (standard PPO (1-done) masking
convention) and flattens the per-instance `EasyTaxiObservation.as_vector()`
into `(N, OBS_DIM)`.

Interface (what the PPO loop expects):
    env = BatchedEasyTaxiEnv(num_envs=512, max_steps=400, path_length=100)
    state = env.reset(key)            # BatchedEasyTaxiState, state.obs is (N, 11)
    state, reward, done = step(env, state, action)   # action (N, 2)

OBS_DIM = 11 (5 goal-centric scalars + 6 short collision rays).
"""

from functools import partial
from typing import Tuple

import jax
import equinox
import chex
from jax import numpy as jnp

from env.easytaxi import EasyTaxiEnv, EasyTaxiEnvState, _sample_spawn

# OBS_DIM easy-taxi observation vector length (5 goal-centric scalars + 6 rays).
OBS_DIM = 11
DEFAULT_MAX_STEPS = 600

# env params/state per instance are static (baked into the jitted step)


class BatchedEasyTaxiEnv(equinox.Module):
    sub_sizes: Tuple[int, int, int]
    params: Tuple
    init_states: Tuple
    map_ids: Tuple[int, int, int]
    max_steps: int
    path_length: int

    def __init__(self, num_envs: int, max_steps: int, path_length: int):
        base, rem = divmod(num_envs, 3)
        self.sub_sizes = tuple(base + (1 if i < rem else 0) for i in range(3))
        self.map_ids = (0, 1, 2)
        self.max_steps = max_steps
        self.path_length = path_length
        params, init_states = [], []
        for i in range(3):
            key = jax.random.PRNGKey(42 + i)
            p, s = EasyTaxiEnv.init_params(key, i, max_steps, path_length)
            params.append(p)
            init_states.append(s)
        self.params = tuple(params)
        self.init_states = tuple(init_states)

    @property
    def num_envs(self) -> int:
        return sum(self.sub_sizes)


# alias so the PPO entry point can select the env module generically
BatchedEnv = BatchedEasyTaxiEnv


class BatchedEasyTaxiState(equinox.Module):
    sub_states: Tuple[EasyTaxiEnvState, EasyTaxiEnvState, EasyTaxiEnvState]
    obs: chex.Array


def _broadcast_state(state: EasyTaxiEnvState, n: int) -> EasyTaxiEnvState:
    return jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), state)


def _sub_obs(state_i: EasyTaxiEnvState, params) -> chex.Array:
    """Batched observation vector (n_i, OBS_DIM) for one sub-batch."""
    obs = jax.vmap(partial(EasyTaxiEnv.get_observation, env_params=params), in_axes=(0,))(
        state_i
    )
    # as_vector only pads true 0-dim scalars; under vmap the scalar leaves are
    # already 1-d, so build the (n, OBS_DIM) vector explicitly here.
    return jnp.concatenate(
        [
            obs.goal_dx[:, None],
            obs.goal_dy[:, None],
            obs.goal_dist[:, None],
            obs.heading_error[:, None],
            obs.speed[:, None],
            obs.collision_rays,
        ],
        axis=-1,
    )


def _where_reset(done: chex.Array, st: EasyTaxiEnvState, init_st: EasyTaxiEnvState):
    def where_leaf(x, y):
        mask = done.reshape((done.shape[0],) + (1,) * (y.ndim - 1))
        return jnp.where(mask, jnp.broadcast_to(x, y.shape), y)

    return jax.tree.map(lambda x, y: where_leaf(x, y), init_st, st)


def reset(env: BatchedEasyTaxiEnv, key: chex.PRNGKey) -> BatchedEasyTaxiState:
    """Fresh per-episode state per instance via vmap'd `_sample_spawn` (each of
    the N envs gets an independent random spawn+heading; goal + obstacles stay
    from the per-map template). Uses the pure-jnp helper (no vmap-of-jit-with-
    static-equinox-module), so each env in the batch actually randomizes."""
    sub_states = []
    obs_parts = []
    for i in range(3):
        n = env.sub_sizes[i]
        ki = jax.random.fold_in(key, i + 1)
        keys = jax.random.split(ki, n)  # (n, 2) per-env PRNG keys
        template = env.init_states[i]
        st_i = jax.vmap(_sample_spawn, in_axes=(0, None))(keys, template)
        sub_states.append(st_i)
        obs_parts.append(_sub_obs(st_i, env.params[i]))
    return BatchedEasyTaxiState(
        sub_states=tuple(sub_states), obs=jnp.concatenate(obs_parts, axis=0)
    )


@partial(jax.jit, static_argnames=("params", "sub_sizes"))
def _step_jit(
    params: Tuple,
    sub_sizes: Tuple[int, int, int],
    init_states: Tuple,
    state: BatchedEasyTaxiState,
    action: chex.Array,
) -> Tuple[BatchedEasyTaxiState, chex.Array, chex.Array]:
    key = jax.random.PRNGKey(0)
    offsets = (
        0,
        sub_sizes[0],
        sub_sizes[0] + sub_sizes[1],
        sub_sizes[0] + sub_sizes[1] + sub_sizes[2],
    )
    actions = [action[offsets[i]: offsets[i + 1]] for i in range(3)]

    new_sub_states = []
    obs_parts = []
    reward_parts = []
    done_parts = []
    for i in range(3):
        _obs_i, st_i, rew_i, done_i, _info_i = jax.vmap(
            partial(EasyTaxiEnv.step, env_params=params[i]),
            in_axes=(None, 0, 0),
        )(key, state.sub_states[i], actions[i])
        final_st_i = _where_reset(done_i, st_i, init_states[i])
        new_sub_states.append(final_st_i)
        obs_parts.append(_sub_obs(final_st_i, params[i]))
        reward_parts.append(rew_i)
        done_parts.append(done_i)

    new_state = BatchedEasyTaxiState(
        sub_states=tuple(new_sub_states), obs=jnp.concatenate(obs_parts, axis=0)
    )
    reward = jnp.concatenate(reward_parts, axis=0)
    done = jnp.concatenate(done_parts, axis=0)
    return new_state, reward, done


def step(
    env: BatchedEasyTaxiEnv, state: BatchedEasyTaxiState, action: chex.Array
) -> Tuple[BatchedEasyTaxiState, chex.Array, chex.Array]:
    return _step_jit(env.params, env.sub_sizes, env.init_states, state, action)
