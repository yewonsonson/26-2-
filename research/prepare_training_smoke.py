"""Inspect two RGB demonstrations and write a 10-update BC-RNN smoke config.

This uses the two demonstrations for plumbing checks only. It does not create
a research train/test split or a meaningful performance benchmark.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args()
    import h5py
    import numpy as np
    from PIL import Image, ImageDraw
    from robomimic.config import config_factory

    project = args.project.resolve()
    dataset = args.dataset.resolve()
    output = project / "outputs" / "rgb_data_smoke"
    output.mkdir(parents=True, exist_ok=True)
    report = {"purpose": "two-demo data and training plumbing only", "dataset": str(dataset),
              "policy_performance_result": False, "demonstrations": []}
    preview = Image.new("RGB", (5 * 84, 2 * 108), "white")
    draw = ImageDraw.Draw(preview)
    with h5py.File(dataset, "r") as handle:
        keys = sorted(handle["data"].keys(), key=lambda x: int(x.split("_")[-1]))
        assert len(keys) == 2, "smoke dataset should contain exactly two demos"
        for row, key in enumerate(keys):
            group = handle["data"][key]
            actions = group["actions"]
            frames = group["obs"]["agentview_image"]
            assert len(actions) == len(frames)
            assert frames.shape[1:] == (84, 84, 3)
            assert frames.dtype == np.uint8
            assert np.isfinite(actions[:]).all()
            samples = np.linspace(0, len(actions) - 1, 5).astype(int)
            for col, t in enumerate(samples):
                preview.paste(Image.fromarray(frames[t]), (col * 84, row * 108 + 20))
                draw.text((col * 84 + 2, row * 108 + 2), "{} t={}".format(key, t), fill="black")
            report["demonstrations"].append({
                "key": key, "frames": len(actions), "action_shape": list(actions.shape),
                "rgb_shape": list(frames.shape), "observation_keys": sorted(group["obs"].keys()),
            })
        report["filter_keys_present_but_not_used_for_smoke"] = list(handle.get("mask", {}).keys())
    preview.save(output / "two_demo_contact_sheet.png")
    report["status"] = "passed"
    (output / "data_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    config = config_factory("bc")
    with config.unlocked():
        config.experiment.name = "lift_rgb_bc_rnn_SMOKE_ONLY"
        config.experiment.validate = False
        config.experiment.epoch_every_n_steps = 10
        config.experiment.rollout.enabled = False
        config.experiment.render_video = False
        config.experiment.save.enabled = True
        config.experiment.save.every_n_epochs = 1
        config.train.data = [{"path": str(dataset)}]
        config.train.output_dir = str(project / "outputs" / "training_smoke")
        config.train.num_data_workers = 0
        config.train.hdf5_cache_mode = "all"
        config.train.hdf5_load_next_obs = False
        config.train.hdf5_filter_key = None
        config.train.hdf5_validation_filter_key = None
        config.train.seq_length = 10
        config.train.batch_size = 4
        config.train.num_epochs = 1
        config.train.seed = 1
        config.train.cuda = True
        config.observation.modalities.obs.low_dim = [
            "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
        config.observation.modalities.obs.rgb = ["agentview_image"]
        config.observation.encoder.rgb.core_class = "VisualCore"
        config.observation.encoder.rgb.core_kwargs = {
            "feature_dimension": 64, "backbone_class": "ResNet18Conv",
            "backbone_kwargs": {"pretrained": False, "input_coord_conv": False},
            "pool_class": "SpatialSoftmax", "pool_kwargs": {"num_kp": 32},
        }
        config.observation.encoder.rgb.obs_randomizer_class = None
        config.algo.rnn.enabled = True
        config.algo.rnn.horizon = 10
        config.algo.rnn.hidden_dim = 128
        config.algo.rnn.num_layers = 1
        config.algo.rnn.open_loop = False
    config_dir = project / "configs"
    config_dir.mkdir(exist_ok=True)
    path = config_dir / "lift_rgb_bc_rnn_smoke.json"
    config.dump(filename=str(path))
    print(json.dumps({"data_check": report, "config_written": str(path),
                      "warning": "10 updates only; no validation or task success measured"}, indent=2))


if __name__ == "__main__":
    main()
