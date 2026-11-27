"""Value network for the robotaxi PPO agent (assignment 2).

Adapted from ``rl-with-flax-nnx/2_ppo_mujoco_unitreego1/ppo.py``. The robotaxi
value function takes the same 38-dim observation the policy uses (there is no
privileged state in this env) and outputs a single scalar state value.
Architecture: 512-256-128 MLP with SiLU, running-stats observation
normalization, zero-init output head.
"""

import jax
import jax.numpy as jnp
from flax import nnx

from ppo.policy import RunningStats


class ValueNN(nnx.Module):
    """State-value estimator: 38-dim obs -> scalar value."""

    def __init__(self, obs_dim: int, rngs: nnx.Rngs):
        self.dense_1 = nnx.Linear(obs_dim, 512, kernel_init=nnx.initializers.orthogonal(), rngs=rngs)
        self.dense_2 = nnx.Linear(512, 256, kernel_init=nnx.initializers.orthogonal(), rngs=rngs)
        self.dense_3 = nnx.Linear(256, 128, kernel_init=nnx.initializers.orthogonal(), rngs=rngs)
        self.out = nnx.Linear(128, 1, kernel_init=nnx.initializers.zeros_init(), rngs=rngs)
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
        return self.out(x)
