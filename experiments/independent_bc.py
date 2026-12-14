"""Five independent BC datasets conditional on a shared teacher and evaluation protocol."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from experiments.compare_offline_rl_responsive import (
    collect_teacher_dataset, cross_game_response_offline, eval_offline,
    train_bc, train_teacher,
)

OUT = Path(__file__).resolve().parents[1] / "build" / "independent_bc.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    teacher, meta = train_teacher("starpilot", 200000, 42, device)
    meta["actual_steps"] = teacher.num_timesteps
    print("Teacher", meta, flush=True)
    rows = []
    for seed in range(142, 147):
        dataset, info = collect_teacher_dataset(teacher, "starpilot", 100000, seed)
        digest = hashlib.sha256()
        for tensor in (dataset.obs, dataset.actions, dataset.rewards, dataset.next_obs, dataset.dones):
            digest.update(memoryview(tensor.numpy()).cast("B"))
        info["sha256"] = digest.hexdigest()
        print("Dataset", info, flush=True)
        np.random.seed(42)
        random.seed(42)
        torch.manual_seed(42)
        model = train_bc(dataset, device, steps=3000)
        del dataset
        torch.manual_seed(1042)
        returns = eval_offline(model, "bc", "starpilot", 1042, 100, device,
                               deterministic=False, return_episodes=True)
        response = cross_game_response_offline(model, "bc", device)
        rows.append(dict(dataset=info, returns=returns, response=response))
        print(seed, np.mean(returns), response, flush=True)
        del model
    payload = dict(teacher=meta, learner_seed=42, eval_seed=1042, grad_steps=3000,
                   torch_version=str(torch.__version__), device=str(device), rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
