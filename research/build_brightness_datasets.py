"""Build and audit fixed/random brightness datasets; never start training.

For every source training frame, K derived demos contain exactly the same K
brightness candidates in both modes. Random mode changes their assignment over
time with a fixed cyclic permutation. Validation demos stay unaugmented.
Fixed mode has zero transitions; random mode is a reference with B transitions.
A proposed timing method must later use the SAME B and permutation operations.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def transform(images, factors):
    import numpy as np
    assert images.ndim == 4 and images.shape[-1] == 3
    assert images.dtype == np.uint8
    assert factors.shape == (len(images),)
    scaled = images.astype(np.float32) * factors[:, None, None, None]
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def choose_events(length, count, gap, rng):
    """Uniform feasible subsets: increasing indices in 1..length-1."""
    import numpy as np
    slots = length - 1 - (gap - 1) * max(count - 1, 0)
    if slots < count:
        raise ValueError(f"Cannot place {count} events with gap {gap} in {length} frames")
    if count == 0:
        return np.array([], dtype=np.int64)
    base = np.sort(rng.choice(slots, size=count, replace=False)) + 1
    events = base + np.arange(count) * (gap - 1)
    assert events[0] >= 1 and events[-1] < length
    assert np.all(np.diff(events) >= gap)
    return events


def make_traces(levels, length, events):
    import numpy as np
    phase = np.searchsorted(events, np.arange(length), side="right")
    fixed = np.repeat(levels[:, None], length, axis=1)
    random = levels[(np.arange(len(levels))[:, None] + phase[None, :]) % len(levels)]
    return {"fixed": fixed, "random": random}


def pool_hashes(images):
    return sorted(hashlib.sha256(frame.tobytes()).digest() for frame in images)


def build(source_path, template_path, output_dir, levels, event_count, gap, seed):
    import h5py
    import numpy as np

    source_path, template_path, output_dir = map(Path, (source_path, template_path, output_dir))
    assert source_path.is_file() and template_path.is_file()
    assert not output_dir.exists(), "Choose a NEW output directory; no files are overwritten."
    levels = np.asarray(levels, dtype=np.float32)
    assert len(levels) >= 2 and len(np.unique(levels)) == len(levels)
    assert np.all(levels > 0) and np.isfinite(levels).all()
    assert event_count > 0 and gap >= 1
    with template_path.open() as stream:
        template = json.load(stream)
    assert template["train"]["hdf5_load_next_obs"] is False
    assert template["experiment"].get("ckpt_path") is None, "Use from-scratch baseline training settings."
    assert template["train"]["hdf5_filter_key"] == "train"
    assert template["train"]["hdf5_validation_filter_key"] == "valid"
    assert template["observation"]["modalities"]["obs"]["rgb"] == ["agentview_image"]
    assert template["observation"]["encoder"]["rgb"]["obs_randomizer_class"] is None
    source_hash = sha256_file(source_path)
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "building", "source": str(source_path.resolve()),
        "source_sha256": source_hash, "generator_sha256": sha256_file(__file__),
        "augmentation_seed": seed, "levels": [float(x) for x in levels],
        "random_events_per_derived_demo": event_count, "minimum_event_gap": gap,
        "transformation": "clip(round(uint8_RGB * factor), 0, 255)",
        "train_mapping": [], "valid_mapping": [],
        "notes": ["No action or robot state modification",
                  "Validation stays clean; this does not evaluate brightness robustness",
                  "Same per-source-frame candidate multiset in fixed and random",
                  "Per-derived-demo exposure histograms need not match",
                  "Fixed has zero events and is a reference, not a budget-matched timing control",
                  "No sensitivity-guided proposed schedule implemented in this builder"],
    }
    rng = np.random.default_rng(seed)
    paths = {mode: output_dir / f"{mode}.hdf5" for mode in ("fixed", "random")}
    handles = {}
    with h5py.File(source_path, "r") as source:
        train = sorted(source["mask/train"].asstr()[:].tolist(), key=lambda s: int(s[5:]))
        valid = sorted(source["mask/valid"].asstr()[:].tolist(), key=lambda s: int(s[5:]))
        assert train and valid and set(train).isdisjoint(valid)
        assert set(train) | set(valid) == set(source["data"].keys())
        assert "next_obs" not in source[f"data/{train[0]}"], "Builder currently expects obs-only RGB dataset."
        try:
            for mode, path in paths.items():
                handle = h5py.File(path, "x")
                handles[mode] = handle
                for key, value in source.attrs.items():
                    handle.attrs[key] = value
                data = handle.create_group("data")
                for key, value in source["data"].attrs.items():
                    data.attrs[key] = value
                handle.create_group("mask")
            train_names, valid_names = [], []
            total = 0
            for source_index, original in enumerate(train):
                group = source[f"data/{original}"]
                images = group["obs/agentview_image"][:]
                length = len(group["actions"])
                assert images.shape == (length, 84, 84, 3) and images.dtype == np.uint8
                assert int(group.attrs["num_samples"]) == length
                events = choose_events(length, event_count, gap, rng)
                traces = make_traces(levels, length, events)
                names = []
                for lane in range(len(levels)):
                    name = f"demo_{len(train_names)}"
                    names.append(name)
                    train_names.append(name)
                    total += length
                    for mode, handle in handles.items():
                        source.copy(group, handle["data"], name=name)
                        destination = handle[f"data/{name}"]
                        destination["obs/agentview_image"][...] = transform(images, traces[mode][lane])
                        destination.attrs["augmentation_source_demo"] = original
                        destination.attrs["augmentation_lane"] = lane
                        destination.attrs["augmentation_mode"] = mode
                manifest["train_mapping"].append({"source": original, "derived": names, "length": length, "events": events.tolist()})
                if (source_index + 1) % 20 == 0 or source_index + 1 == len(train):
                    print(f"Built {source_index + 1}/{len(train)} source training demos", flush=True)
            for original in valid:
                name = f"demo_{len(train_names) + len(valid_names)}"
                valid_names.append(name)
                group = source[f"data/{original}"]
                total += len(group["actions"])
                for handle in handles.values():
                    source.copy(group, handle["data"], name=name)
                manifest["valid_mapping"].append({"source": original, "derived": name})
            for handle in handles.values():
                handle["data"].attrs["total"] = total
                handle["mask"].create_dataset("train", data=np.asarray(train_names, dtype="S"))
                handle["mask"].create_dataset("valid", data=np.asarray(valid_names, dtype="S"))
        finally:
            for handle in handles.values():
                handle.close()

    # Check actual stored pixels and labels, not only trace metadata.
    with h5py.File(source_path, "r") as source, h5py.File(paths["fixed"], "r") as fixed, h5py.File(paths["random"], "r") as random:
        for handle in (fixed, random):
            tr = set(handle["mask/train"].asstr()[:].tolist())
            va = set(handle["mask/valid"].asstr()[:].tolist())
            assert tr.isdisjoint(va) and tr | va == set(handle["data"].keys())
            assert len(tr) == len(train) * len(levels) and len(va) == len(valid)
            assert handle["data"].attrs["total"] == sum(len(handle[f"data/{n}/actions"]) for n in tr | va)
            assert handle["data"].attrs["env_args"] == source["data"].attrs["env_args"]
        for index, item in enumerate(manifest["train_mapping"]):
            original = source[f"data/{item['source']}"]
            images = original["obs/agentview_image"][:]
            traces = make_traces(levels, len(images), np.asarray(item["events"]))
            stored = {}
            for mode, handle in (("fixed", fixed), ("random", random)):
                candidates = []
                for lane, name in enumerate(item["derived"]):
                    group = handle[f"data/{name}"]
                    for key in ("actions", "states", "rewards", "dones"):
                        if key in original:
                            assert np.array_equal(group[key][:], original[key][:]), (mode, name, key)
                    for key in original["obs"]:
                        if key != "agentview_image":
                            assert np.array_equal(group[f"obs/{key}"][:], original[f"obs/{key}"][:]), (mode, name, key)
                    pixels = group["obs/agentview_image"][:]
                    assert np.array_equal(pixels, transform(images, traces[mode][lane]))
                    expected_events = 0 if mode == "fixed" else event_count
                    assert np.count_nonzero(np.diff(traces[mode][lane])) == expected_events
                    candidates.append(pixels)
                stored[mode] = np.stack(candidates)
            for t in range(len(images)):
                assert pool_hashes(stored["fixed"][:, t]) == pool_hashes(stored["random"][:, t]), (item["source"], t)
            if (index + 1) % 20 == 0 or index + 1 == len(manifest["train_mapping"]):
                print(f"Audited {index + 1}/{len(manifest['train_mapping'])} source training demos", flush=True)
        for item in manifest["valid_mapping"]:
            original = source[f"data/{item['source']}"]
            for handle in (fixed, random):
                copied = handle[f"data/{item['derived']}"]
                for key in original:
                    if isinstance(original[key], h5py.Dataset):
                        assert np.array_equal(original[key][:], copied[key][:])
                for key in original["obs"]:
                    assert np.array_equal(original[f"obs/{key}"][:], copied[f"obs/{key}"][:])
    assert sha256_file(source_path) == source_hash, "Source file changed."
    manifest.update({"status": "audit_passed", "source_train_demos": len(train), "source_valid_demos": len(valid),
                     "derived_train_demos": len(train) * len(levels), "derived_valid_demos": len(valid),
                     "total_stored_transitions_per_mode": total,
                     "numpy_version": np.__version__, "h5py_version": h5py.__version__,
                     "outputs": {mode: {"path": str(path.resolve()), "sha256": sha256_file(path)} for mode, path in paths.items()}})
    project = Path(__file__).resolve().parent
    for mode, path in paths.items():
        config = copy.deepcopy(template)
        config["experiment"]["name"] = f"lift_brightness_{mode}_{output_dir.name}"
        config["train"]["data"] = [{"path": str(path.resolve())}]
        config["train"]["output_dir"] = str(project / "outputs/brightness_pilot")
        (output_dir / f"{mode}_train.json").write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items() if key not in ("train_mapping", "valid_mapping")}, indent=2))
    print("Datasets and configs prepared. Training has NOT started.", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/lift_ph_rgb_v15.hdf5"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/lift_rgb_bc_rnn_baseline_pilot.json"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--factors", nargs="+", type=float, default=[0.8, 0.9, 1.0])
    parser.add_argument("--events", type=int, default=4)
    parser.add_argument("--min-gap", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1001)
    args = parser.parse_args()
    build(args.source, args.baseline_config, args.output_dir, args.factors, args.events, args.min_gap, args.seed)


if __name__ == "__main__":
    main()
