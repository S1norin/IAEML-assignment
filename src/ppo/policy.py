"""Tanh-squashed Gaussian policy for the robotaxi PPO agent (assignment 2).

Adapted from ``rl-with-flax-nnx/2_ppo_mujoco_unitreego1/ppo.py``. The robotaxi
observation is 38-dim and the action is 2-dim ``(accel, steer)`` in
``[-1, 1]^2``. Architecture: 512-256-128 MLP with SiLU activations, a
running-stats observation normalizer (Welford), a per-action ``log_std``
parameter, and a tanh squash of a Gaussian sample.
"""

import jax
import jax.numpy as jnp
from flax import nnx


def no_running_stats(key, var):
    """nnx ``wrt`` filter: every variable except the running-stats normalizer.

    The normalizer holds computed statistics (updated manually each update),
    not learned parameters, so it is excluded from the optimizer.
    """
    return "running_stats" not in key


class RunningStats(nnx.Module):
    """Running mean/std of observations via Welford's algorithm.

    Used to normalize observations before the policy/value MLPs. ``count``
    starts at 0 so the initial std is 1 (no normalization) until data arrives.
    """

    def __init__(self, in_features: int):
        self.in_features: int = in_features
        self.mean = nnx.Variable(jnp.zeros(in_features, dtype=jnp.float32))
        self.m2 = nnx.Variable(jnp.zeros(in_features, dtype=jnp.float32))
        self.count = nnx.Variable(0)

    @property
    def std(self):
        return jnp.where(
            jnp.bool(self.count),
            jnp.sqrt(self.m2 / self.count) + 1e-8,
            jnp.ones_like(self.mean),
        )

    def update(self, x):
        """Update running statistics with a batch ``x`` of shape (..., in_features)."""
        x = x.reshape(-1, self.in_features)
        batch_mean = jnp.mean(x, axis=0)
        batch_count = x.shape[0]
        batch_m2 = jnp.var(x, axis=0) * batch_count
        delta = batch_mean - self.mean
        new_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / new_count)
        new_m2 = self.m2 + batch_m2 + delta**2 * (self.count * batch_count) / new_count

        self.mean.value = new_mean
        self.m2.value = new_m2
        self.count.value = new_count


class SquashedGaussianPolicy(nnx.Module):
    """Gaussian policy with a tanh squash onto ``[-1, 1]^action_dim``.

    The action is ``tanh(mu + std * z)`` with ``z ~ N(0, I)``. ``log_prob`` and
    ``entropy`` include the tanh Jacobian correction so PPO's ratio and entropy
    bonus are computed for the squashed distribution.
    """

    def __init__(self, obs_dim: int, action_dim: int, rngs: nnx.Rngs):
        self.action_dim = action_dim

        self.dense_1 = nnx.Linear(obs_dim, 512, kernel_init=nnx.initializers.orthogonal(), rngs=rngs)
        self.dense_2 = nnx.Linear(512, 256, kernel_init=nnx.initializers.orthogonal(), rngs=rngs)
        self.dense_3 = nnx.Linear(256, 128, kernel_init=nnx.initializers.orthogonal(), rngs=rngs)

        # zero-init the mean head so the initial policy is ~deterministic 0
        self.mu = nnx.Linear(128, action_dim, kernel_init=nnx.initializers.zeros_init(), rngs=rngs)
        self.log_std = nnx.Param(jnp.zeros(action_dim))

        self.running_stats = RunningStats(in_features=obs_dim)

    def __call__(self, obs):
        # stop_gradient: the normalizer is a running statistic, not a learned
        # parameter (gradients must not flow into its mean/m2/count)
        x = (obs - jax.lax.stop_gradient(self.running_stats.mean)) / jax.lax.stop_gradient(
            self.running_stats.std
        )
        x = nnx.silu(self.dense_1(x))
        x = nnx.silu(self.dense_2(x))
        x = nnx.silu(self.dense_3(x))
        mu = self.mu(x)
        std = (nnx.softplus(self.log_std) + 0.01) * jnp.ones_like(mu)
        return mu, std

    @nnx.jit
    def sample_action(self, obs, key: jax.random.PRNGKey):
        """Sample a squashed action. obs (B, obs_dim) -> (action, raw, log_prob)."""
        assert obs.ndim == 2, "Input must be (batch_size, obs_dim)"
        mu, std = self(obs)
        raw_action = mu + std * jax.random.normal(key, shape=mu.shape)
        action = nnx.tanh(raw_action)
        log_prob = self.log_prob(raw_action, mu, std)
        return action, raw_action, log_prob

    def log_prob(self, raw_action, loc, scale):
        """Log-prob of the squashed action given the pre-squash sample."""
        log_prob_normal = -0.5 * (
            jnp.square((raw_action - loc) / scale) + jnp.log(2 * jnp.pi * scale**2)
        ).sum(axis=-1, keepdims=True)
        # log(1 - tanh(x)^2) in a numerically stable form
        log_det_jacobian = 2.0 * (
            jnp.log(2.0) - raw_action - jax.nn.softplus(-2.0 * raw_action)
        ).sum(axis=-1, keepdims=True)
        return log_prob_normal - log_det_jacobian

    def entropy(self, loc, scale, key: jax.random.PRNGKey):
        """Monte-Carlo entropy of the tanh-squashed Gaussian (no closed form)."""
        raw_action_sampled = loc + scale * jax.random.normal(key, shape=loc.shape)
        entropy_normal = 0.5 * (1 + jnp.log(2 * jnp.pi * scale**2)).sum(axis=-1, keepdims=True)
        log_det_jacobian = 2.0 * (
            jnp.log(2.0) - raw_action_sampled - jax.nn.softplus(-2.0 * raw_action_sampled)
        ).sum(axis=-1, keepdims=True)
        return entropy_normal + log_det_jacobian
