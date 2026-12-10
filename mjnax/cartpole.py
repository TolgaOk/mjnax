import chex
import jax
import jax.numpy as jnp
from gymnax.environments import spaces

from mjnax.mjxenv import MjxEnvironment, MjxModelType, MjxStateType


class CartPole(MjxEnvironment):
    """Infinite horizon cart pole environment with repeated actions"""

    xml_path: str = "assets/cartpole.xml"
    n_repeat_act: int = 4

    def calculate_reward(
        self,
        key: chex.PRNGKey,
        state: MjxStateType,
        next_state: MjxStateType,
        action: int | float | chex.Array,
        params: MjxModelType,
    ) -> chex.Array:
        """Positive reward for upright position. Reward is in range [0, 1]"""
        pole_angular_pos_cos = jnp.cos(state.qpos[:][1])
        return (-pole_angular_pos_cos).min()

    def get_obs(self, key: chex.PRNGKey, state: MjxStateType, params: MjxModelType) -> chex.Array:
        """Cosine and sine of the angular position and angular velocity"""
        pole_angular_pos_sin = jnp.sin(state.qpos[-1][1])
        pole_angular_pos_cos = jnp.cos(state.qpos[-1][1])
        horizontal_pos = state.qpos[-1][0]
        angular_vel = state.qvel[-1][1] / (jnp.pi)
        horizontal_vel = state.qvel[-1][0]
        return jnp.array(
            [
                pole_angular_pos_sin,
                pole_angular_pos_cos,
                horizontal_pos,
                angular_vel,
                horizontal_vel,
            ]
        )

    def is_terminal(
        self, key: chex.PRNGKey, state: MjxStateType, params: MjxModelType
    ) -> chex.Array:
        """Always false (infinite horizon)"""
        return False

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return 1

    def observation_space(self, params: MjxModelType):
        """Observation space of the environment."""
        low = jnp.array(
            [-1, -1, -1, -1, -jnp.inf],
            dtype=jnp.float32,
        )
        high = jnp.array(
            [1, 1, 1, 1, jnp.inf],
            dtype=jnp.float32,
        )
        return spaces.Box(low, high, (5,), jnp.float32)

    def action_space(self, params: MjxModelType):
        """Action space of the environment."""
        low = jnp.array(
            [-1.0],
            dtype=jnp.float32,
        )
        high = jnp.array(
            [1.0],
            dtype=jnp.float32,
        )
        return spaces.Box(low, high, (1,), jnp.float32)


class DiscretizedCartPole(CartPole):
    """
    Discretized cart pole environment.

    Extends the Cart Pole environment by applying one-hot discretization
    to action and state spaces, allowing finite MDP analysis.
    """

    n_bins = 7

    def get_obs(self, key: chex.PRNGKey, state: MjxStateType, params: MjxModelType) -> chex.Array:
        """Applies observation function to state."""
        pole_pos = state.qpos[-1][-1] / jnp.pi
        pole_pos_index = (
            jnp.digitize(jnp.mod(pole_pos / 2 - 0.5, 1) * 2 - 1, jnp.linspace(-1, 1, self.n_bins))
            - 1
        )

        pole_vel = state.qvel[-1][-1] / jnp.pi
        pole_vel_index = jnp.digitize(jnp.clip(pole_vel, -1, 1), jnp.linspace(-1, 1, 11)) - 1

        cart_pos = state.qpos[-1][0]
        cart_pos_index = jnp.digitize(jnp.clip(cart_pos, -1, 1), jnp.linspace(-1, 1, 11)) - 1

        cart_vel = state.qpos[-1][0] / 3
        cart_vel_index = jnp.digitize(jnp.clip(cart_vel, -1, 1), jnp.linspace(-1, 1, 11)) - 1

        disc_obs = (
            jnp.array([pole_pos_index, pole_vel_index, cart_pos_index, cart_vel_index])
            * (self.n_bins ** jnp.arange(4))
        ).sum()
        return jax.nn.one_hot(disc_obs, self.num_states)

    def step_mjx(
        self, key: chex.PRNGKey, state: MjxStateType, action: chex.Array, params: MjxModelType
    ) -> int | float | chex.Array:
        """Step Pendulum by converting the discrete actions to continuous ones."""
        cont_action = jnp.einsum("a,a->", jnp.linspace(-1, 1, self.num_actions), action)
        return super().step_mjx(key, state, cont_action, params)

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return 3

    @property
    def num_states(self) -> int:
        """Number of states possible in environment."""
        return self.n_bins**4

    def observation_space(self, params: MjxModelType):
        """One hot observation space of the environment."""
        low = jnp.zeros(
            self.num_states,
            dtype=jnp.float32,
        )
        high = jnp.ones(
            self.num_states,
            dtype=jnp.float32,
        )
        return spaces.Box(low, high, (self.num_states,), jnp.float32)

    def action_space(self, params: MjxModelType):
        """One hot action space of the environment."""
        low = jnp.zeros(
            self.num_states,
            dtype=jnp.float32,
        )
        high = jnp.ones(
            self.num_states,
            dtype=jnp.float32,
        )
        return spaces.Box(low, high, (self.num_actions,), jnp.float32)
