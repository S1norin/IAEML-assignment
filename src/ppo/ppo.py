"""PPO core: GAE advantages and the clipped-surrogate train step (assignment 2).

Adapted from ``rl-with-flax-nnx/2_ppo_mujoco_unitreego1/ppo.py``. Deliberate
change: discount ``gamma=0.99`` to match the env's potential-based reward
shaping gamma (keeps the shaping admissible). The ``(1-done)`` mask makes GAE
and the value target correct across auto-reset episode boundaries.
"""

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from ppo.policy import SquashedGaussianPolicy  # noqa: F401  (type hint)
from ppo.value import ValueNN  # noqa: F401  (type hint)

DISCOUNT = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
ENTROPY_COEF = 0.01


@nnx.jit
def compute_advantage_and_target(
    value_nn: ValueNN, obs: jax.Array, rewards: jax.Array, dones: jax.Array
):
    """GAE advantages and value targets for an unroll.

    obs (B, T, obs_dim), rewards (B, T), dones (B, T) ->
    advantages (B, T), target_values (B, T). The last value in the unroll is
    used as the bootstrap for the final timestep; terminal steps (done=1)
    zero the bootstrap via the (1-done) mask.
    """
    B, T, _ = obs.shape
    values = value_nn(obs.reshape(B * T, -1)).reshape(B, T)
    values_t, values_t1 = values[:, :-1], values[:, 1:]
    deltas = rewards + DISCOUNT * (1.0 - dones) * values_t1 - values_t

    def scan(adv_next, data):
        delta_t, done_t = data
        adv = delta_t + DISCOUNT * GAE_LAMBDA * (1.0 - done_t) * adv_next
        return adv, adv

    init = jnp.zeros(B)
    _, gae_T = jax.lax.scan(scan, init, (deltas.T, dones.T), reverse=True)
    gae = gae_T.T
    target_values = gae + values_t
    return gae, target_values


@nnx.jit
def train_step(
    batch: dict,
    policy: SquashedGaussianPolicy,
    value: ValueNN,
    policy_optimizer,
    value_optimizer,
    key: jax.random.PRNGKey,
):
    """One PPO minibatch update (clipped surrogate + entropy + value MSE)."""
    advantages = batch["advantages"]
    adv_std = jnp.std(advantages)
    adv_norm = (advantages - jnp.mean(advantages)) / jnp.where(adv_std > 1e-6, adv_std, 1e-6)
    adv_norm = jnp.nan_to_num(adv_norm, nan=0.0, posinf=0.0, neginf=0.0)

    def policy_loss_fn(policy):
        # keep the Gaussian in a sane range so log_prob/entropy stay finite;
        # clamp the stored log_std so the bound persists across updates
        policy.log_std.value = jnp.clip(policy.log_std.value, -5.0, 2.0)
        mu, std = policy(batch["obs"])
        new_log_probs = policy.log_prob(batch["raw_actions"], loc=mu, scale=std)
        # bound the ratio so exp(logp - old_logp) cannot overflow to inf
        log_ratio = jnp.clip(new_log_probs - batch["old_log_probs"], -20.0, 20.0)
        ratio = jnp.exp(log_ratio)
        surr1 = ratio * adv_norm
        surr2 = jnp.clip(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_norm
        policy_loss = -jnp.minimum(surr1, surr2)
        entropy = policy.entropy(mu, std, key)
        return jnp.mean(jnp.nan_to_num(policy_loss - ENTROPY_COEF * entropy, nan=0.0))

    def value_loss_fn(value):
        values = value(batch["obs"])
        return jnp.mean(jnp.nan_to_num((values - batch["target_values"]) ** 2, nan=0.0))

    p_loss, p_grad = nnx.value_and_grad(policy_loss_fn)(policy)
    policy_optimizer.update(policy, p_grad)
    v_loss, v_grad = nnx.value_and_grad(value_loss_fn)(value)
    value_optimizer.update(value, v_grad)
    # never return NaN to the caller (a single bad minibatch must not poison the run)
    p_loss = jnp.nan_to_num(p_loss, nan=0.0)
    v_loss = jnp.nan_to_num(v_loss, nan=0.0)
    return p_loss, v_loss


@nnx.jit
def entropy_of(policy, obs, key):
    """Mean per-action entropy of the current policy over a batch (logging)."""
    mu, std = policy(obs)
    return jnp.mean(policy.entropy(mu, std, key))
