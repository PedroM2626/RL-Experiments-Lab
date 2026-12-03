"""VDN + QMIX in Flax (MARL extension; parity with earlier phase §3.3).

VDN: Q_tot = sum_a Q_a (additive factorization).
QMIX: Q_tot = monotonic hypernetwork mixer (weights >= 0 via abs) over
  Q_a, conditioned on global state (72D). Embed 32.
Shared Q-networks: ActorOnly (MLP 128/128, n_actions output).
"""

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax



class QMixer(nn.Module):
    """Monotonic mixing network (weights >= 0 through abs).

    `kernel_scale` scales the initial hypernetwork kernels of the two weight layers and `vdn_skip`
    adds the plain sum of the agent values to the mixed value (Q_tot = sum_a Q_a + mix(Q, s)), so the
    mixer starts as a perturbation of VDN. `bounded` and `skip_weight` are documented below. Both default to the original network (1.0, False): the
    default initial gain of this mixer is far above 1, which is what makes the bootstrapped target
    diverge in the section 15.6 diagnosis."""
    n_agents: int
    embed: int = 32
    kernel_scale: float = 1.0
    vdn_skip: bool = False
    bounded: bool = False
    skip_weight: float = 0.0

    @nn.compact
    def __call__(self, q_a, state):
        # q_a: (B,A); state: (B,S)
        init = nn.initializers.variance_scaling(self.kernel_scale ** 2, "fan_in", "truncated_normal")
        w1 = nn.Dense(self.n_agents * self.embed, kernel_init=init)(state)
        # bounded: w1 in (0, 1) and w2 on the simplex, so dQ_tot/dQ_a = sum_e w2_e w1_ae elu'(.) <= 1
        # for every agent and every state (VDN is the case w = 1): the bootstrapped target can then
        # not amplify an error, which the unconstrained |.| weights allow (section 15.6).
        w1 = nn.sigmoid(w1) if self.bounded else jnp.abs(w1)
        w1 = w1.reshape((-1, self.n_agents, self.embed))
        b1 = nn.Dense(self.embed)(state)
        h = nn.elu(jnp.einsum("ba,bae->be", q_a, w1) + b1)
        w2 = nn.Dense(self.embed, kernel_init=init)(state)
        w2 = (nn.softmax(w2, axis=-1) if self.bounded else jnp.abs(w2)).reshape((-1, self.embed, 1))
        b2 = nn.Dense(1)(state).squeeze(-1)
        out = jnp.einsum("be,beo->bo", h, w2).squeeze(-1) + b2
        if self.skip_weight > 0.0:
            # convex mix with the VDN sum: with `bounded`, dQ_tot/dQ_a lies in [skip_weight, 1] for every
            # agent and state, so the mixer can neither amplify (gain <= 1) nor go dead (gain >= w)
            out = self.skip_weight * q_a.sum(-1) + (1.0 - self.skip_weight) * out
        return out + q_a.sum(-1) if self.vdn_skip else out


def ql_target(qnet, mixer, tgt_params, obs2, state2, rew, done, gamma=0.99, kind="vdn",
              online_params=None):
    """TD target r + gamma (1-d) Q_tot^target(s', a*): each agent's best next action, then summed
    (VDN) or mixed (QMIX). With `online_params` the action a* is chosen by the ONLINE network
    and valued by the target network (double Q-learning, PyMARL's QMIX default); without it, by
    the target network alone.

    Until 02/12/2026 the flat update evaluated the target network at the actions already
    taken at s (`act`), i.e. r + gamma Q_target(s', a_t): not Q-learning, and not even
    a greedy bootstrap. Every flat vdn/qmix cell published before that date used it."""
    B, A = obs2.shape[:2]
    flat = obs2.reshape(B * A, -1)
    q = qnet.apply(tgt_params["q"], flat).reshape(B, A, -1)
    if online_params is None:
        best = q.max(-1)
    else:
        a_star = qnet.apply(online_params["q"], flat).reshape(B, A, -1).argmax(-1)
        best = jnp.take_along_axis(q, a_star[..., None], axis=-1)[..., 0]
    tot = best.sum(-1) if kind == "vdn" else mixer.apply(tgt_params["mix"], best, state2)
    return rew + gamma * (1.0 - done) * tot


def make_ql_update(qnet, mixer, optimizer, gamma=0.99, kind="vdn", double_q=False, huber=False):
    @jax.jit
    def update(params, opt_state, tgt_params, obs, act, rew, obs2, state,
               state2, done):
        B, A = act.shape

        def loss_fn(p):
            q = qnet.apply(p["q"], obs.reshape(B * A, -1)).reshape(B, A, -1)
            qa = q[jnp.arange(B)[:, None], jnp.arange(A), act]
            qtot = qa.sum(-1) if kind == "vdn" else mixer.apply(p["mix"], qa, state)
            target = ql_target(qnet, mixer, tgt_params, obs2, state2, rew, done, gamma, kind,
                               online_params=p if double_q else None)
            err = qtot - jax.lax.stop_gradient(target)
            return (optax.huber_loss(err) if huber else err ** 2).mean()

        loss, grads = jax.value_and_grad(loss_fn)(params)
        upd, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, upd), opt_state, loss

    return update
