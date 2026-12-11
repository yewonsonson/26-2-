"""Offline matched-history diagnostic; this does NOT measure robot success.

The frozen policy sees equal current images but different brightness histories.
Only training demonstrations are sampled. Each history begins with reset RNN
state and is no longer than its checkpoint's RNN reset horizon.
"""
import argparse
import csv
import json
from pathlib import Path


def matched_histories(images, factor):
    import numpy as np
    assert images.ndim == 4 and images.shape[-1] == 3 and images.dtype == np.uint8
    assert factor > 0
    held = np.clip(np.rint(images.astype(np.float32) * factor), 0, 255).astype(np.uint8)
    abrupt = images.copy()
    abrupt[-1] = held[-1]
    assert np.array_equal(held[-1], abrupt[-1])
    return held, abrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("data/lift_ph_rgb_v15.hdf5"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--demos", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--factors", nargs="+", type=float, default=[0.8, 1.2])
    args = parser.parse_args()
    assert args.agent.is_file() and args.dataset.is_file()
    assert args.demos > 0 and all(x > 0 for x in args.factors)
    assert not args.output_dir.exists(), "Choose a new output directory."

    import h5py
    import numpy as np
    import torch
    import robomimic.utils.file_utils as FileUtils

    assert torch.cuda.is_available(), "CUDA unavailable; check your active virtual environment."
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    policy, checkpoint = FileUtils.policy_from_checkpoint(
        ckpt_path=str(args.agent), device=torch.device("cuda:0"), verbose=False)
    config, _ = FileUtils.config_from_checkpoint(ckpt_dict=checkpoint)
    assert config.algo.rnn.enabled and not config.algo.rnn.open_loop
    assert not config.algo.gmm.enabled and not config.algo.gaussian.enabled, "This diagnostic expects the current deterministic BC-RNN."
    assert list(config.observation.modalities.obs.rgb) == ["agentview_image"]
    assert config.train.hdf5_filter_key == "train"
    low_dim = list(config.observation.modalities.obs.low_dim)
    assert "object" not in low_dim
    horizon = min(int(config.train.seq_length), int(config.algo.rnn.horizon))
    assert horizon >= 2
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    image_rows = []

    def predict(base, images):
        policy.start_episode()
        with torch.inference_mode():
            for i, image in enumerate(images):
                obs = {key: value[i] for key, value in base.items()}
                obs["agentview_image"] = image
                action = policy(ob=obs)
        action = np.asarray(action)
        assert action.shape == (7,) and np.isfinite(action).all()
        return action

    def mse(action, target):
        return float(np.mean((action - target) ** 2))

    with h5py.File(args.dataset, "r") as f:
        train = sorted(f["mask/train"].asstr()[:].tolist())
        valid = set(f["mask/valid"].asstr()[:].tolist())
        assert set(train).isdisjoint(valid)
        count = min(args.demos, len(train))
        selected = sorted(rng.choice(train, size=count, replace=False).tolist())
        for demo_name in selected:
            group = f["data"][demo_name]
            length = len(group["actions"])
            assert length >= horizon
            times = sorted(set([horizon - 1, max(horizon - 1, length // 2), length - 1]))
            for t in times:
                start = t - horizon + 1
                images = group["obs/agentview_image"][start:t + 1]
                assert images.shape == (horizon, 84, 84, 3) and images.dtype == np.uint8
                base = {key: group[f"obs/{key}"][start:t + 1] for key in low_dim}
                target = group["actions"][t]
                clean = predict(base, images)
                repeat = predict(base, images)
                black = predict(base, np.zeros_like(images))
                image_rows.append({
                    "demo": demo_name, "t": t,
                    "clean_mse": mse(clean, target),
                    "black_mse": mse(black, target),
                    "black_minus_clean_mse": mse(black, target) - mse(clean, target),
                    "black_clean_action_l2": float(np.linalg.norm(black - clean)),
                    "repeat_clean_action_l2": float(np.linalg.norm(repeat - clean)),
                })
                for factor in args.factors:
                    held_images, abrupt_images = matched_histories(images, factor)
                    held = predict(base, held_images)
                    abrupt = predict(base, abrupt_images)
                    rows.append({
                        "demo": demo_name, "t": t, "relative_t": t / max(length - 1, 1),
                        "history_length": horizon, "factor": factor,
                        "current_images_identical": True,
                        "clean_mse": mse(clean, target),
                        "held_mse": mse(held, target),
                        "abrupt_mse": mse(abrupt, target),
                        "abrupt_minus_held_mse": mse(abrupt, target) - mse(held, target),
                        "abrupt_held_action_l2": float(np.linalg.norm(abrupt - held)),
                        "held_clean_action_l2": float(np.linalg.norm(held - clean)),
                        "current_channel_clip_fraction": float(np.mean(images[-1].astype(np.float32) * factor > 255)),
                    })
            print(f"Completed {demo_name}: {len(times)} matched history windows", flush=True)

    for filename, data in [("history_metrics.csv", rows), ("image_ablation.csv", image_rows)]:
        with (args.output_dir / filename).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    by_factor = {}
    for factor in args.factors:
        subset = [row for row in rows if row["factor"] == factor]
        by_factor[str(factor)] = {
            "windows": len(subset),
            "mean_abrupt_held_action_l2": float(np.mean([r["abrupt_held_action_l2"] for r in subset])),
            "mean_abrupt_minus_held_mse": float(np.mean([r["abrupt_minus_held_mse"] for r in subset])),
            "median_abrupt_minus_held_mse": float(np.median([r["abrupt_minus_held_mse"] for r in subset])),
            "fraction_abrupt_mse_greater_than_held": float(np.mean([r["abrupt_minus_held_mse"] > 0 for r in subset])),
        }
    summary = {
        "purpose": "offline diagnostics only; not task success, final validation, or scheduler training",
        "agent": str(args.agent.resolve()), "dataset": str(args.dataset.resolve()),
        "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
        "sampling_seed": args.seed, "split": "train", "selected_demos": selected,
        "history_length": horizon, "windows": len(image_rows),
        "repeat_clean_action_l2_max": max(r["repeat_clean_action_l2"] for r in image_rows),
        "mean_black_clean_action_l2": float(np.mean([r["black_clean_action_l2"] for r in image_rows])),
        "mean_black_minus_clean_mse": float(np.mean([r["black_minus_clean_mse"] for r in image_rows])),
        "by_factor": by_factor,
        "limits": ["Training demonstrations only; descriptive and not an independent generalization test",
                   "Three windows per demonstration are correlated, not independent trials",
                   "Zero images are an out-of-distribution diagnostic, not proof of task failure",
                   "Each window resets the RNN; no hidden-state carryover or reset within a window",
                   "Action sensitivity and expert-action MSE are proxies, not failure probabilities",
                   "No claim that held brightness is always better than abrupt brightness"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
