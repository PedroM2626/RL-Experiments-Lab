"""Gates the section 6.3 responsive, floor-audited Offline RL benchmark on starpilot."""
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.path.join(ROOT, "results", "offline_rl_responsive.json")


@pytest.fixture(scope="module")
def data():
    with open(ARTIFACT, encoding="utf-8") as f:
        return json.load(f)


def test_teacher_and_dataset_are_valid_and_responsive(data):
    t = data["teacher"]
    assert t["recipe"] == "16x256"
    assert t["eval_100_stoch"] > 2.5
    assert t["response"]["responsive"] is True
    assert t["response"]["max_pairwise_tv"] > 0.3
    assert data["dataset"]["n_steps"] == 100000
    assert data["dataset"]["mean_episode_return"] > 2.0


def test_offline_methods_beat_random_stochastic_and_read_screen(data):
    s = data["summary"]
    for m in ("bc", "iql", "cql"):
        assert s[m]["vs_random_stoch"]["excludes_zero"] is True, m
        assert s[m]["vs_random_stoch"]["mean"] > 0.0, m
    for m in ("bc", "iql", "dt"):
        assert s[m]["responsive_seeds"] == 3, m
    assert s["dt"]["tv_mean"] > s["cql"]["tv_mean"]
    # All four intervals include zero. Equivalence was not tested.
    for m in ("bc", "iql", "cql", "dt"):
        assert s[m]["vs_random_det"]["excludes_zero"] is False, m


@pytest.mark.parametrize("args", [
    ("missing", [42, 43], 1), ("starpilot", [42, 47], 100),
    ("starpilot", [42, 43], 101), ("starpilot", [42, 42], 20),
    ("starpilot", [42], 20), ("starpilot", [42, 43], 0),
])
def test_floor_validation(args):
    from experiments.compare_offline_rl_responsive import checked_floor
    with pytest.raises(ValueError):
        checked_floor(*args)


def test_seeded_collectors(monkeypatch):
    import gymnasium as gym
    import numpy as np
    import torch
    from experiments import compare_offline_rl as legacy
    from experiments import compare_offline_rl_responsive as responsive

    class Env:
        def __init__(self):
            self.action_space = gym.spaces.Discrete(15)

        def reset(self):
            return np.zeros((3, 4, 4), dtype=np.uint8), {}

        def step(self, action):
            return self.reset()[0], float(action), False, False, {}

        def close(self):
            pass

    for module in (legacy, responsive):
        monkeypatch.setattr(module, "make_procgen_env", lambda *a, **kw: Env())

    def draw(seed):
        old = legacy.collect_offline_dataset(n_steps=128, seed=seed)[0]
        new = responsive.collect_teacher_dataset(None, "starpilot", 128, seed, teacher_prob=0)[0]
        return old.actions, new.actions

    for a, b, c in zip(draw(42), draw(42), draw(43)):
        assert torch.equal(a, b)
        assert not torch.equal(a, c)


def test_vector_evaluations_use_one_reset_and_correct_interval(monkeypatch):
    import numpy as np
    import torch
    from experiments import compare_offline_rl as legacy
    from experiments import compare_offline_rl_responsive as responsive

    class OneStep:
        def __init__(self):
            self.resets = 0
            self.episode = 0

        def reset(self):
            self.resets += 1
            return np.array([[0]])

        def step(self, actions):
            self.episode += 1
            return np.array([[self.episode]]), [float(self.episode)], [True], [{}]

    class Policy:
        def eval(self):
            pass

        def act(self, obs, deterministic=False):
            return torch.zeros(1, dtype=torch.long)

        def predict(self, obs, deterministic):
            return [0], None

    envs = []

    def factory(**kwargs):
        env = OneStep()
        env.close = lambda: None
        envs.append(env)
        return env

    for module in (legacy, responsive):
        monkeypatch.setattr(module, "make_eval_env", factory)
    assert responsive._eval_sb3(Policy(), "starpilot", 1042, 3, False) == 2
    assert responsive.eval_offline(Policy(), "bc", "starpilot", 1042, 3, "cpu", False,
                                   return_episodes=True) == [1, 2, 3]
    result = legacy.evaluate_offline_policy(Policy(), "bc", n_episodes=3, device="cpu")
    assert result["ci95"] == pytest.approx([-0.484, 4.484], abs=0.001)
    assert [e.resets for e in envs] == [1, 1, 1]


def test_procgen_collection_replay():
    """Exercise the actual Gym/Gymnasium boundary when Procgen is installed."""
    pytest.importorskip("procgen")
    import torch
    from experiments.compare_offline_rl import collect_offline_dataset
    from experiments.compare_offline_rl_responsive import collect_teacher_dataset

    class FixedTeacher:
        def predict(self, obs, deterministic):
            return [0], None

    def collect():
        return (collect_offline_dataset("bossfight", 128, seed=42)[0],
                collect_teacher_dataset(FixedTeacher(), "starpilot", 128, seed=42)[0])

    for first, repeat in zip(collect(), collect()):
        for field in ("obs", "actions", "next_obs", "rewards", "dones", "rtg", "timesteps"):
            assert torch.equal(getattr(first, field), getattr(repeat, field)), field
