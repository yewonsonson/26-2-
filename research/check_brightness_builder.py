"""CPU fixture checks for a builder that changes research training data.

The fixture is synthetic, not a robot learning result. No real data or models
are used. This does not establish server compatibility or policy performance.
"""
import importlib.util
import json
import tempfile
from pathlib import Path


def main():
    import h5py
    import numpy as np
    script = Path(__file__).with_name("build_brightness_datasets.py")
    spec = importlib.util.spec_from_file_location("builder", script)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    template = Path(__file__).parent / "server_evidence/configs/lift_rgb_bc_rnn_baseline_pilot.json"
    rng = np.random.default_rng(73)
    checked = 0
    for length in range(20, 70):
        events = builder.choose_events(length, 4, 4, rng)
        traces = builder.make_traces(np.array([0.8, 0.9, 1.0], dtype=np.float32), length, events)
        assert np.all(np.sort(traces["fixed"], axis=0) == np.sort(traces["random"], axis=0))
        assert all(np.count_nonzero(np.diff(row)) == 4 for row in traces["random"])
        for row in traces["random"]:
            assert len(np.where(np.diff(row) != 0)[0]) == 4
        checked += 1
    assert np.array_equal(builder.choose_events(36, 4, 4, np.random.default_rng(1001)),
                          builder.choose_events(36, 4, 4, np.random.default_rng(1001)))
    try:
        builder.choose_events(10, 4, 4, rng)
        raise AssertionError("Impossible schedule accepted")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory(prefix="brightness_builder_check_") as tmp:
        root = Path(tmp)
        source_path = root / "source.hdf5"
        with h5py.File(source_path, "x") as f:
            f.attrs["fixture"] = "synthetic; not research data"
            data = f.create_group("data")
            data.attrs["env_args"] = json.dumps({"env_name": "Lift", "type": 1, "env_kwargs": {}})
            total = 0
            for i, length in enumerate((36, 45, 40)):
                group = data.create_group(f"demo_{i}")
                group.attrs["num_samples"] = length
                group.attrs["model_file"] = "fixture model"
                group.create_dataset("actions", data=rng.uniform(-1, 1, (length, 7)).astype(np.float32))
                group.create_dataset("states", data=rng.normal(size=(length, 12)))
                group.create_dataset("rewards", data=np.zeros(length))
                group.create_dataset("dones", data=np.zeros(length, dtype=np.uint8))
                obs = group.create_group("obs")
                obs.create_dataset("agentview_image", data=rng.integers(0, 256, (length, 84, 84, 3), dtype=np.uint8), compression="gzip")
                obs.create_dataset("robot0_eef_pos", data=rng.normal(size=(length, 3)))
                obs.create_dataset("robot0_eef_quat", data=rng.normal(size=(length, 4)))
                obs.create_dataset("robot0_gripper_qpos", data=rng.normal(size=(length, 2)))
                total += length
            data.attrs["total"] = total
            f.create_group("mask")
            f["mask"].create_dataset("train", data=np.array(["demo_0", "demo_1"], dtype="S"))
            f["mask"].create_dataset("valid", data=np.array(["demo_2"], dtype="S"))
        before = builder.sha256_file(source_path)
        first = builder.build(source_path, template, root / "first", [0.8, 0.9, 1.0], 4, 4, 1001)
        second = builder.build(source_path, template, root / "second", [0.8, 0.9, 1.0], 4, 4, 1001)
        assert first["status"] == second["status"] == "audit_passed"
        assert first["derived_train_demos"] == 6 and first["derived_valid_demos"] == 1
        assert first["total_stored_transitions_per_mode"] == 3 * (36 + 45) + 40
        assert first["train_mapping"] == second["train_mapping"]
        assert builder.sha256_file(source_path) == before
        for mode in ("fixed", "random"):
            with h5py.File(root / "first" / f"{mode}.hdf5") as f1, h5py.File(root / "second" / f"{mode}.hdf5") as f2:
                for name in f1["data"]:
                    assert np.array_equal(f1[f"data/{name}/obs/agentview_image"][:], f2[f"data/{name}/obs/agentview_image"][:])
            config = json.loads((root / "first" / f"{mode}_train.json").read_text())
            original = json.loads(template.read_text())
            assert config["algo"] == original["algo"]
            assert config["observation"] == original["observation"]
            assert config["train"]["num_epochs"] == 50 and config["experiment"]["epoch_every_n_steps"] == 100
        try:
            builder.build(source_path, template, root / "first", [0.8, 0.9, 1.0], 4, 4, 1001)
            raise AssertionError("Overwrite was permitted")
        except AssertionError as exc:
            assert "Choose a NEW" in str(exc)
    print(f"PASS: {checked} schedule sizes, feasible spacing and reproducibility, complete synthetic HDF5 build+audit twice, labels/state/validation preservation, configuration preservation and overwrite refusal.")
    print("NOT checked: server execution, robomimic training on generated files, or actual policy performance.")


if __name__ == "__main__":
    main()
