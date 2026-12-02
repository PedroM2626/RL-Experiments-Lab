"""Vectorized adapter for the non-SMAX JaxMARL environments used as POSITIVE CONTROLS.

Same interface as `SmaxVec` (agents, n_agents, n_actions, obs_dim, state_dim,
obs_batch, state_batch, step -> (obs, rew, done, success)) so the IPPO/MAPPO code
under test runs on it unchanged. The reason it exists: the SMAX grid reported a
0.0 win-rate for every algorithm, and a null result is only a finding if the same
code demonstrably learns somewhere it is known to work (section 15.6).

Environments (all fully cooperative, shared team reward, discrete actions):
  mpe_spread               MPE `simple_spread` (3 agents, 25 steps, dense reward)
  overcooked:<layout>      Overcooked (2 agents, 400 steps, sparse +20 per soup)

Like `SmaxVec`, it steps with `step_env` and resets itself: `MultiAgentEnv.step`
auto-resets, which hides the terminal state (see smax_vec.py).

`raw_reward` is the environment's own reward of the last step (what a return is
measured on); `step` returns the *learning* reward, which for Overcooked can add
`shaped_coef` x the dense shaping signal the environment exposes in `info` (the
JaxMARL reference baseline anneals it to zero; evaluation always uses coef 0).
"""

import jax
import jax.numpy as jnp
import numpy as np

ENVS = ("mpe_spread", "overcooked:cramped_room")


def is_jaxmarl_control(name):
    return name == "mpe_spread" or name.startswith("overcooked:")


def make_env(name):
    from jaxmarl import make
    if name == "mpe_spread":
        return make("MPE_simple_spread_v3")
    if name.startswith("overcooked:"):
        from jaxmarl.environments.overcooked import overcooked_layouts
        return make("overcooked", layout=overcooked_layouts[name.split(":", 1)[1]])
    raise ValueError(f"unknown control environment {name!r}; expected one of {ENVS}")


class JaxMarlVec:
    def __init__(self, name="mpe_spread", num_envs=32, seed=0, shaped_coef=0.0):
        self.name = name
        self.env = make_env(name)
        self.agents = list(self.env.agents)
        self.n_agents = len(self.agents)
        self.n_actions = int(self.env.action_space(self.agents[0]).n)
        self.N = num_envs
        self.shaped_coef = float(shaped_coef)
        self.vreset = jax.jit(jax.vmap(self.env.reset))
        self.vstep = jax.jit(jax.vmap(self.env.step_env))
        self.key = jax.random.PRNGKey(seed)
        self.obs, self.state = self.vreset(jax.random.split(self.key, num_envs))
        self.obs_dim = int(np.prod(self.obs[self.agents[0]].shape[1:]))
        self.state_dim = self.obs_dim * self.n_agents
        self.raw_reward = np.zeros(num_envs, np.float32)
        self._ep_sparse = np.zeros(num_envs, np.float32)
        self.terminal = None

    def obs_batch(self):
        return jnp.stack([self.obs[a].reshape(self.N, -1) for a in self.agents], axis=1)

    def state_batch(self):
        return self.obs_batch().reshape(self.N, -1)

    def _masked_replace(self, old, new, mask):
        def sel(a, b):
            if np.shape(a) and np.shape(a)[0] == self.N:
                m = np.asarray(mask).reshape((self.N,) + (1,) * (np.ndim(a) - 1))
                return jnp.where(m, jnp.asarray(b), jnp.asarray(a))
            return a
        if isinstance(old, dict):
            return {k: sel(old[k], new[k]) for k in old}
        return jax.tree.map(sel, old, new)

    def reset_where(self, done):
        self.key, kr = jax.random.split(self.key)
        o2, s2 = self.vreset(jax.random.split(kr, self.N))
        self.obs = self._masked_replace(self.obs, o2, done)
        self.state = self._masked_replace(self.state, s2, done)

    def step(self, acts):
        """acts: (N,A) int. Returns (obs, learning_reward, done, success)."""
        self.key, ks = jax.random.split(self.key)
        dacts = {a: jnp.asarray(acts[:, i]) for i, a in enumerate(self.agents)}
        obs, state, rew, done, info = self.vstep(
            jax.random.split(ks, self.N), self.state, dacts)
        self.obs, self.state = obs, state
        sparse = np.mean([np.asarray(rew[a], np.float32) for a in self.agents], axis=0)
        learn = sparse
        if self.shaped_coef and isinstance(info, dict) and "shaped_reward" in info:
            shaped = np.mean([np.asarray(info["shaped_reward"][a], np.float32)
                              for a in self.agents], axis=0)
            learn = sparse + self.shaped_coef * shaped
        self.raw_reward = sparse
        self._ep_sparse += sparse
        done_all = np.asarray(done["__all__"])
        # "success" has a meaning only where the environment has one: Overcooked,
        # at least one soup delivered in the episode. MPE has none (always False).
        success = np.zeros(self.N, bool)
        if done_all.any():
            if self.name.startswith("overcooked:"):
                success = done_all & (self._ep_sparse > 0)
            self._ep_sparse[done_all] = 0.0
            self.reset_where(done_all)
        return self.obs_batch(), learn.astype(np.float32), done_all, success
