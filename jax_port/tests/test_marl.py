"""MARL tests (SMAX): zero-GPU parity when JAX_PLATFORMS=cpu.

Covers: battle_won, adapter (shapes/autoreset), forwards + finite losses
of ippo/mappo/vdn/qmix/mapoca/tarmac/cte.
Usage: python -m jax_port.tests.test_marl
"""

import jax
import jax.numpy as jnp
import numpy as np


def test_battle_won():
    from jax_port.marl.smax_vec import battle_won
    assert battle_won([True, True, False, False], 2) is True
    assert battle_won([False, False, False, False], 2) is False
    assert battle_won([True, True, True, False], 2) is False
    assert battle_won([True, False, False, False], 2) is True
    return True


def test_adapter():
    from jax_port.marl.smax_vec import SmaxVec
    v = SmaxVec("3m", num_envs=4, seed=0)
    assert (v.n_agents, v.obs_dim, v.state_dim) == (3, 75, 72)
    assert v.n_actions == 8
    rng = np.random.default_rng(0)
    nd = 0
    for _ in range(60):
        obs, rew, done, win = v.step(rng.integers(0, 8, size=(4, 3)))
        assert np.asarray(obs).shape == (4, 3, 75)
        nd += int(done.sum())
    assert nd > 0
    return True


def test_adapter_reads_terminal_state_and_counts_wins():
    """Regression (02/12/2026): `MultiAgentEnv.step` auto-resets, so reading
    `unit_alive` after it saw a fresh episode and every win was False. The
    adapter now steps with `step_env` and resets itself."""
    from jax_port.marl.smax_vec import SmaxVec
    v = SmaxVec("3m", num_envs=4, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(200):          # a random policy ends 3m by a wipe, not a timeout
        _, _, done, win = v.step(rng.integers(0, 8, size=(4, 3)))
        if done.any():
            break
    assert done.any()
    assert v.terminal_alive is not None and not v.terminal_alive.all(),         "terminal state was all-alive: the adapter is reading the reset state again"
    # decisive end-to-end check: kill every enemy of env 0, step once, expect a win
    st = v.state
    inner = st.state
    inner = inner.replace(unit_health=inner.unit_health.at[0, 3:].set(0.0),
                          unit_alive=inner.unit_alive.at[0, 3:].set(False))
    v.state = st.replace(state=inner)
    _, _, done, win = v.step(np.zeros((4, 3), dtype=int))
    assert bool(done[0]) and bool(win[0]), (done, win)
    return True


def test_flat_ql_target_bootstraps_the_greedy_next_action():
    """Regression (02/12/2026): the flat VDN/QMIX target used the action taken at s instead
    of the best next action. Hand-built target-network values make the two disagree."""
    import jax
    import jax.numpy as jnp
    from jax_port.marl.ppo_marl import ActorOnly
    from jax_port.marl.qmix import QMixer, ql_target
    B, A, O, NA = 4, 3, 5, 6
    qnet = ActorOnly(n_actions=NA)
    p = qnet.init(jax.random.PRNGKey(0), jnp.zeros((1, O)))
    obs2 = jax.random.normal(jax.random.PRNGKey(1), (B, A, O))
    rew, done = jnp.arange(B, dtype=jnp.float32), jnp.array([0., 0., 1., 0.])
    q = qnet.apply(p, obs2.reshape(B * A, -1)).reshape(B, A, NA)
    got = ql_target(qnet, None, {"q": p}, obs2, None, rew, done, 0.9, "vdn")
    want = rew + 0.9 * (1 - done) * q.max(-1).sum(-1)
    assert jnp.allclose(got, want, atol=1e-5)
    assert (q.max(-1) > q[..., 0]).any(), "degenerate fixture: action 0 is already the greedy one"
    mixer = QMixer(n_agents=A)
    st = jax.random.normal(jax.random.PRNGKey(2), (B, 7))
    mp = mixer.init(jax.random.PRNGKey(3), jnp.zeros((1, A)), jnp.zeros((1, 7)))
    gq = ql_target(qnet, mixer, {"q": p, "mix": mp}, obs2, st, rew, done, 0.9, "qmix")
    wq = rew + 0.9 * (1 - done) * mixer.apply(mp, q.max(-1), st)
    assert jnp.allclose(gq, wq, atol=1e-5)
    return True


def test_losses():
    from jax_port.backbones import MlpBackbone
    from jax_port.marl.paradigms import (AgentEncoder, AttnCritic,
                                         PolicyHead, TarMACActor,
                                         make_mapoca_update)
    from jax_port.marl.ppo_marl import (ActorOnly, CentralCritic,
                                        make_mappo_update, make_update_float)
    from jax_port.marl.qmix import QMixer, make_ql_update
    from jax_port.networks import ActorCritic
    from jax_port.ppo import make_optimizer
    B, G, NA, O, S = 8, 3, 8, 75, 72
    key = jax.random.PRNGKey(0)
    opt = make_optimizer()
    key, k = jax.random.split(key)
    m = ActorCritic(backbone=MlpBackbone(), n_actions=NA)
    p = m.init(k, jnp.zeros((1, O)), None)
    up, _, _ = make_update_float(m, opt)
    (_, _), loss = up(
        (p, opt.init(p)), jnp.zeros((B, O)), jnp.zeros((B,), jnp.int32),
        jnp.zeros((B,)), jnp.zeros((B,)), jnp.zeros((B,)))
    assert bool(jnp.isfinite(loss)), "ippo"
    ac, cc = ActorOnly(n_actions=NA), CentralCritic()
    key, k1, k2 = jax.random.split(key, 3)
    pa, pc = ac.init(k1, jnp.zeros((1, O))), cc.init(k2, jnp.zeros((1, S)))
    mu = make_mappo_update(ac, cc, opt)
    (_, _), (_, _), loss = mu(
        (pa, opt.init(pa)), (pc, opt.init(pc)), jnp.zeros((B, O)),
        jnp.zeros((B,), jnp.int32), jnp.zeros((B,)), jnp.zeros((B,)),
        jnp.zeros((B,)), jnp.zeros((B, S)))
    assert bool(jnp.isfinite(loss)), "mappo"
    qnet = ActorOnly(n_actions=NA)
    for kind in ("vdn", "qmix"):
        mixer = QMixer(n_agents=G)
        key, k0, k1 = jax.random.split(key, 3)
        pp = {"q": qnet.init(k0, jnp.zeros((1, O))),
              "mix": mixer.init(k1, jnp.zeros((1, G)), jnp.zeros((1, S)))}
        qu = make_ql_update(qnet, mixer, opt, kind=kind)
        _, _, loss = qu(
            pp, opt.init(pp), pp, jnp.zeros((B, G, O)),
            jnp.zeros((B, G), jnp.int32), jnp.zeros((B,)),
            jnp.zeros((B, G, O)), jnp.zeros((B, S)), jnp.zeros((B, S)),
            jnp.zeros((B,)))
        assert bool(jnp.isfinite(loss)), kind
    enc, cri = AgentEncoder(), AttnCritic(n_actions=NA)
    pol = PolicyHead(n_actions=NA)
    key, k0, k1, k2 = jax.random.split(key, 4)
    ap = {"enc": enc.init(k0, jnp.zeros((1, O))),
          "pol": pol.init(k1, jnp.zeros((1, 64)))}
    cp = cri.init(k2, jnp.zeros((1, G, 64)), jnp.zeros((1, G, NA)),
                  jnp.zeros((1, S)))
    mp = make_mapoca_update(enc, cri, pol, opt, NA)
    _, _, loss = mp(
        (ap, opt.init(ap)), (cp, opt.init(cp)), jnp.zeros((B, G, O)),
        jnp.zeros((B, G), jnp.int32), jnp.zeros((B, G)), jnp.zeros((B,)),
        jnp.zeros((B, S)))
    assert bool(jnp.isfinite(loss)), "mapoca"
    tm = TarMACActor(n_actions=NA)
    key, k = jax.random.split(key)
    pt = tm.init(k, jnp.zeros((1, G, O)))
    assert tm.apply(pt, jnp.zeros((2, G, O))).shape == (2, G, NA)
    return True


def test_recurrent_ql_loss():
    from jax_port.marl.qmix import QMixer
    from jax_port.marl.recurrent import REC_H, RecurrentQ, make_ql_seq_update
    from jax_port.ppo import make_optimizer
    S, L, A, O, St = 2, 4, 3, 75, 72
    key = jax.random.PRNGKey(123)
    qnet = RecurrentQ(n_actions=8)
    mixer = QMixer(n_agents=A)
    opt = make_optimizer()
    key, k0, k1 = jax.random.split(key, 3)
    p = {
        "q": qnet.init(k0, jnp.zeros((1, L, O)), jnp.zeros((1, REC_H)), jnp.zeros((1, L), bool)),
        "mix": mixer.init(k1, jnp.zeros((1, A)), jnp.zeros((1, St))),
    }
    opt_state = opt.init(p)
    for kind in ("vdn", "qmix"):
        update = make_ql_seq_update(qnet, mixer, opt, kind=kind)
        p_upd, opt_upd, loss = update(
            p, opt_state, p,
            jnp.zeros((S, L, A, O)),
            jnp.zeros((S, L, A), jnp.int32),
            jnp.ones((S, L)),  # positive reward
            jnp.zeros((S, L, A, O)),
            jnp.zeros((S, L, St)),
            jnp.zeros((S, L, St)),
            jnp.zeros((S, L)),
        )
        assert bool(jnp.isfinite(loss)), f"recurrent {kind} loss not finite"
    return True


def test_marl_sequential_buffer():
    from jax_port.marl.train_ql import MARLSequentialBuffer
    from jax_port.marl.recurrent import RecurrentQ, make_ql_seq_update
    from jax_port.marl.qmix import QMixer

    N, A, O, St = 4, 3, 16, 24
    L = 8
    buf = MARLSequentialBuffer(capacity=1000, n_envs=N, n_agents=A, obs_dim=O, state_dim=St)
    rng = np.random.default_rng(42)

    # Insert sequential steps where each environment has a unique identifier in obs
    for t in range(50):
        # In obs, store [env_id, t, ...] to verify causality
        o = np.zeros((N, A, O), np.float32)
        for env_i in range(N):
            o[env_i, :, 0] = float(env_i)
            o[env_i, :, 1] = float(t)
        a = rng.integers(0, 5, size=(N, A)).astype(np.int32)
        r = np.ones(N, np.float32) * 0.5
        o2 = np.copy(o)
        o2[:, :, 1] += 1.0
        s = np.zeros((N, St), np.float32)
        s2 = np.zeros((N, St), np.float32)
        d = np.zeros(N, bool)
        buf.add(o, a, r, o2, s, s2, d)

    bo, ba, br, bst, bd = buf.sample_seq(rng, batch=2, L=L)
    assert bo.shape == (2, L + 1, A, O), f"Unexpected bo shape: {bo.shape}"
    assert ba.shape == (2, L, A), f"Unexpected ba shape: {ba.shape}"
    assert bd.shape == (2, L), f"Unexpected bd shape: {bd.shape}"

    # Verify that each sampled trajectory comes from a SINGLE environment and is chronological
    for b in range(2):
        env_id = bo[b, 0, 0, 0]
        # All steps must match the same environment
        assert np.all(bo[b, :, :, 0] == env_id), "Sequence mixed multiple environments!"
        # Time steps must be strictly contiguous: t, t+1, t+2, ...
        times = bo[b, :, 0, 1]
        diffs = np.diff(times)
        assert np.all(diffs == 1.0), f"Sequence time steps are not contiguous: {times}"

    # Verify end-to-end forward/backward with update function
    from jax_port.marl.recurrent import REC_H
    from jax_port.ppo import make_optimizer
    qnet = RecurrentQ(n_actions=5)
    mixer = QMixer(n_agents=A)
    opt = make_optimizer()
    k0, k1 = jax.random.split(jax.random.PRNGKey(42))
    p = {
        "q": qnet.init(k0, jnp.zeros((1, L, O)), jnp.zeros((1, REC_H)), jnp.zeros((1, L), bool)),
        "mix": mixer.init(k1, jnp.zeros((1, A)), jnp.zeros((1, St))),
    }
    opt_state = opt.init(p)
    update = make_ql_seq_update(qnet, mixer, opt, kind="qmix")
    p_upd, opt_upd, loss = update(
        p, opt_state, p,
        jnp.asarray(bo[:, :-1]), jnp.asarray(ba), jnp.asarray(br),
        jnp.asarray(bo[:, 1:]),
        jnp.asarray(bst[:, :-1]), jnp.asarray(bst[:, 1:]),
        jnp.asarray(bd),
    )
    assert bool(jnp.isfinite(loss)), "Loss is not finite with MARLSequentialBuffer"
    return True


def test_qmix_mixer_gain():
    """Section 15.6: the default QMixer starts with a gain far above 1 per agent, which is what lets the
    bootstrapped target amplify its own error; the bounded mixer cannot, and with a skip weight it cannot go dead."""
    import jax
    import jax.numpy as jnp
    from jax_port.marl.qmix import QMixer
    A, S, B = 3, 11, 64
    q = jax.random.normal(jax.random.PRNGKey(0), (B, A)) * 3.0
    st = jax.random.normal(jax.random.PRNGKey(1), (B, S))

    def per_agent_gain(m):
        mp = m.init(jax.random.PRNGKey(2), jnp.zeros((1, A)), jnp.zeros((1, S)))
        g = jax.vmap(jax.grad(lambda a, s: m.apply(mp, a[None], s[None])[0]))(q, st)
        return g                                                           # (B, A) = dQ_tot/dQ_a

    default = per_agent_gain(QMixer(n_agents=A))
    assert float(default.sum(-1).mean()) > 3.0, "default mixer no longer starts above VDN's gain"
    bounded = per_agent_gain(QMixer(n_agents=A, bounded=True))
    assert float(bounded.max()) <= 1.0 + 1e-5 and float(bounded.min()) >= -1e-6
    skip = per_agent_gain(QMixer(n_agents=A, bounded=True, skip_weight=0.5))
    assert float(skip.max()) <= 1.0 + 1e-5 and float(skip.min()) >= 0.5 - 1e-5
    return True


def test_double_q_target_picks_the_action_with_the_online_network():
    import jax
    import jax.numpy as jnp
    from jax_port.marl.ppo_marl import ActorOnly
    from jax_port.marl.qmix import ql_target
    B, A, O, NA = 5, 2, 4, 6
    qnet = ActorOnly(n_actions=NA)
    tgt = qnet.init(jax.random.PRNGKey(0), jnp.zeros((1, O)))
    onl = qnet.init(jax.random.PRNGKey(7), jnp.zeros((1, O)))
    obs2 = jax.random.normal(jax.random.PRNGKey(1), (B, A, O))
    rew, done = jnp.ones(B), jnp.zeros(B)
    qt = qnet.apply(tgt, obs2.reshape(B * A, -1)).reshape(B, A, NA)
    a_star = qnet.apply(onl, obs2.reshape(B * A, -1)).reshape(B, A, NA).argmax(-1)
    want = 1.0 + 0.9 * jnp.take_along_axis(qt, a_star[..., None], -1)[..., 0].sum(-1)
    got = ql_target(qnet, None, {"q": tgt}, obs2, None, rew, done, 0.9, "vdn", online_params={"q": onl})
    assert jnp.allclose(got, want, atol=1e-5)
    plain = ql_target(qnet, None, {"q": tgt}, obs2, None, rew, done, 0.9, "vdn")
    assert not jnp.allclose(got, plain), "degenerate fixture: online and target agree on every argmax"
    return True


def test_mapoca_update_variants_are_finite():
    import jax
    import jax.numpy as jnp
    import optax
    from jax_port.marl.paradigms import AgentEncoder, AttnCritic, PolicyHead, make_mapoca_update
    B, G, O, NA, S = 8, 3, 6, 5, 18
    enc, cri, pol = AgentEncoder(), AttnCritic(n_actions=NA), PolicyHead(n_actions=NA)
    k = jax.random.split(jax.random.PRNGKey(0), 4)
    pe = enc.init(k[0], jnp.zeros((1, O)))
    pp = pol.init(k[1], jnp.zeros((1, 64)))
    pc = cri.init(k[2], jnp.zeros((1, G, 64)), jnp.zeros((1, G, NA)), jnp.zeros((1, S)))
    obs = jax.random.normal(k[3], (B, G, O))
    act = jnp.zeros((B, G), jnp.int32)
    old_lp = jnp.full((B, G), -jnp.log(float(NA)))
    ret, st = jnp.linspace(-20.0, 1.0, B), jax.random.normal(k[3], (B, S))
    for kw in ({}, {"adv_norm": True}, {"detach_critic": True}, {"adv_mc": True}, {"adv_mc": True, "adv_norm": True}):
        opt = optax.adam(3e-4)
        upd = make_mapoca_update(enc, cri, pol, opt, NA, **kw)
        a_s = ({"enc": pe, "pol": pp}, opt.init({"enc": pe, "pol": pp}))
        c_s = (pc, opt.init(pc))
        _, _, loss = upd(a_s, c_s, obs, act, old_lp, ret, st)
        assert bool(jnp.isfinite(loss)), kw
    return True


def run_all():
    """Entry point used by tests.run_tests: every case, not just test_losses."""
    return {
        "battle_won": test_battle_won(),
        "adapter_terminal_state": test_adapter_reads_terminal_state_and_counts_wins(),
        "flat_ql_target": test_flat_ql_target_bootstraps_the_greedy_next_action(),
        "qmix_mixer_gain": test_qmix_mixer_gain(),
        "double_q_target": test_double_q_target_picks_the_action_with_the_online_network(),
        "mapoca_variants": test_mapoca_update_variants_are_finite(),
        "adapter": test_adapter(),
        "losses": test_losses(),
        "recurrent_ql_loss": test_recurrent_ql_loss(),
        "marl_sequential_buffer": test_marl_sequential_buffer(),
    }


if __name__ == "__main__":
    for name, ok in run_all().items():
        print(f"{name} OK ({ok})", flush=True)
    print("MARL_TESTS_OK")


