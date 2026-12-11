"""Validate the full rendered Lift dataset and prepare (do not run) a pilot.

Run from the remote project root after prepare_training_smoke.py.
This deliberately short configuration is not a reproduction of paper results.
"""
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    dataset = root / "data/lift_ph_rgb_v15.hdf5"
    destination = root / "configs/lift_rgb_bc_rnn_baseline_pilot.json"
    summary_path = root / "outputs/baseline_data_check.json"
    if destination.exists() or summary_path.exists():
        raise FileExistsError("Pilot configuration or summary already exists; inspect before replacing.")
    with h5py.File(dataset, "r") as f:
        demos = set(f["data"].keys())
        splits = {}
        for key in ("train", "valid"):
            splits[key] = {
                value.decode() if isinstance(value, bytes) else str(value)
                for value in f[f"mask/{key}"][:]
            }
            assert splits[key] <= demos, f"Missing trajectories in {key}"
        assert not (splits["train"] & splits["valid"]), "Split overlap"
        assert splits["train"] | splits["valid"] == demos, "Unassigned trajectories"
        lengths = []
        for name in sorted(demos):
            group = f[f"data/{name}"]
            actions = group["actions"][:]
            images = group["obs/agentview_image"]
            assert actions.ndim == 2 and actions.shape[1] == 7
            assert np.isfinite(actions).all()
            assert images.shape == (len(actions), 84, 84, 3)
            assert images.dtype == np.uint8
            lengths.append(len(actions))
        summary = {
            "status": "passed",
            "dataset": str(dataset),
            "demonstrations": len(demos),
            "train_demonstrations": len(splits["train"]),
            "validation_demonstrations": len(splits["valid"]),
            "transitions": sum(lengths),
            "minimum_length": min(lengths),
            "maximum_length": max(lengths),
            "image_shape": [84, 84, 3],
            "action_dimension": 7,
            "note": "Validation is for development; no independent final rollout test has been run.",
        }
    with (root / "configs/lift_rgb_bc_rnn_smoke.json").open() as stream:
        config = json.load(stream)
    config["experiment"].update({
        "name": "lift_rgb_bc_rnn_baseline_pilot",
        "validate": True,
        "epoch_every_n_steps": 100,
        "validation_epoch_every_n_steps": 10,
        "render_video": True,
    })
    config["experiment"]["save"].update({
        "every_n_epochs": 10,
        "on_best_validation": False,
        "on_best_rollout_return": False,
        "on_best_rollout_success_rate": False,
    })
    config["experiment"]["rollout"].update({
        "enabled": True, "n": 10, "horizon": 400, "rate": 10,
        "warmstart": 0, "terminate_on_success": True,
    })
    config["train"].update({
        "data": [{"path": str(dataset)}],
        "output_dir": str(root / "outputs/baseline_pilot"),
        "hdf5_filter_key": "train",
        "hdf5_validation_filter_key": "valid",
        "batch_size": 8,
        "num_epochs": 50,
        "seed": 1,
    })
    destination.write_text(json.dumps(config, indent=4) + "\n")
    summary_path.parent.mkdir(exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Prepared only; training has NOT started: {destination}")


if __name__ == "__main__":
    main()
