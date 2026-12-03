"""HRL arms of the port: how many frames one decision holds its action, and which buffer rows an update sees.

Until 03/12/2026 `flat` went through the 4-frame macro and was the `skip4` program under another name
(docs/jax-port.md 15.4.2). Needs procgen and the port venv.
Usage: python -m jax_port.tests.test_hrl
"""

import os
import tempfile
import types

import numpy as np


def test_flat_holds_one_frame():
    from jax_port.train_hrl import DUR, MacroGym3, arm_dur
    assert arm_dur("flat") == 1
    assert all(arm_dur(a) == DUR == 4 for a in ("skip4", "hrl", "hrl_learned"))
    n = 4
    prims = np.full(n, 4, np.int32)                       # no-op
    flat, skip = MacroGym3("jumper", n, 0, 7), MacroGym3("jumper", n, 0, 7)
    ref = MacroGym3("jumper", n, 0, 7)
    _, _, _, frames_flat = flat.step_macro(prims, arm_dur("flat"))
    _, _, _, frames_skip = skip.step_macro(prims, arm_dur("skip4"))
    assert (frames_flat, frames_skip) == (n, 4 * n), (frames_flat, frames_skip)
    ref.env.act(prims)                                    # exactly one primitive frame
    _, d, _ = ref.env.observe()
    assert np.array_equal(flat.obs, d["rgb"] if isinstance(d, dict) else d)
    return True


def _rows_per_update(module, run):
    """Rows of the reward buffer handed to GAE at each update."""
    seen, real = [], module.compute_gae

    def spy(rew, *args, **kwargs):
        seen.append(rew.shape[0])
        return real(rew, *args, **kwargs)

    module.compute_gae = spy
    try:
        run()
    finally:
        module.compute_gae = real
    return seen


def test_hrl_update_sees_only_written_rows():
    """The budget runs out 3 rows into the second rollout; until 03/12/2026 the update got a 4th,
    never written, row."""
    from jax_port import train_hrl as H
    n, rows = 4, 8
    args = types.SimpleNamespace(
        game="jumper", arm="flat", seed=3, frames=n * rows + n * 3, num_envs=n, rollout=rows, minibatch=16,
        eval_eps=0, eval_det_eps=0, eval_train_eps=0, eval_envs=4,
        out=os.path.join(tempfile.mkdtemp(), "hrl.json"))
    seen = _rows_per_update(H, lambda: H.train(args))
    assert seen == [rows, 3], seen
    return True


def test_action_repeat_update_sees_only_written_rows():
    from jax_port import bench_action_repeat as B
    n, rows = 4, 8
    seen = _rows_per_update(B, lambda: B.train_action_repeat(
        "jumper", 1, 3, target_frames=n * rows + n * 3, num_envs=n, rollout=rows, minibatch=32))
    assert seen == [rows, 3], seen
    return True


def run_all():
    return {"flat_holds_one_frame": test_flat_holds_one_frame(),
            "hrl_written_rows": test_hrl_update_sees_only_written_rows(),
            "action_repeat_written_rows": test_action_repeat_update_sees_only_written_rows()}


if __name__ == "__main__":
    print(run_all())
    print("HRL_TESTS_OK")
