"""Clean Lift evaluation on shared archived initial states; no training.

Uses each episode's first saved state and model XML from official
run_trained_agent.py output. Restored simulator states AND initial policy
observations are checked across checkpoints. An error aborts instead of being
silently counted as a robot failure. Checkpoint 40 diagnostics are separate
from the predeclared checkpoint 50 primary comparison.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_attribute(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def array_fingerprint(arrays):
    import numpy as np
    digest = hashlib.sha256()
    for key in sorted(arrays):
        value = np.ascontiguousarray(arrays[key])
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def load_initial_cases(path, count):
    import h5py
    import numpy as np
    assert count > 0
    cases = []
    with h5py.File(path, "r") as source:
        names = sorted(source["data"].keys(), key=lambda name: int(name[5:]))
        assert len(names) >= count, f"Only {len(names)} archived episodes; requested {count}"
        env_meta = json.loads(text_attribute(source["data"].attrs["env_args"]))
        for name in names[:count]:
            group = source[f"data/{name}"]
            assert group["states"].ndim == 2 and len(group["states"]) > 0
            state = np.asarray(group["states"][0], dtype=np.float64)
            assert state.ndim == 1 and np.isfinite(state).all()
            model = text_attribute(group.attrs["model_file"])
            assert model.lstrip().startswith("<"), "Expected stored model XML, not a filename"
            initial = {"states": state, "model": model}
            if "ep_meta" in group.attrs:
                initial["ep_meta"] = text_attribute(group.attrs["ep_meta"])
            cases.append({
                "case_id": name, "initial": initial,
                "state_sha256": array_fingerprint({"states": state}),
                "model_xml_sha256": hashlib.sha256(model.encode()).hexdigest(),
                "ep_meta_present": "ep_meta" in initial,
            })
    return cases, env_meta


def initial_observations(obs, keys):
    import numpy as np
    snapshot = {key: np.array(obs[key], copy=True) for key in keys}
    for key, value in snapshot.items():
        assert np.isfinite(value).all(), f"Non-finite initial observation: {key}"
    assert snapshot["agentview_image"].shape == (84, 84, 3)
    assert snapshot["agentview_image"].dtype == np.uint8
    return snapshot


def compare_initial_observations(actual, reference):
    import numpy as np
    assert actual.keys() == reference.keys()
    for key in actual:
        assert np.array_equal(actual[key], reference[key]), (
            f"Initial policy observation differs across checkpoints: {key}. "
            "Stop and inspect environment restoration; do not treat this as task failure.")


def evaluate_episode(policy, env, case, keys, horizon, reference=None,
                     capture_frames=False, video_skip=5):
    import numpy as np
    policy.start_episode()
    # EnvRobosuite.reset_to(model+states) performs the required hard reset.
    obs = env.reset_to(copy.deepcopy(case["initial"]))
    restored = np.asarray(env.get_state()["states"], dtype=np.float64)
    expected = case["initial"]["states"]
    assert restored.shape == expected.shape
    max_error = float(np.max(np.abs(restored - expected)))
    assert np.allclose(restored, expected, atol=1e-10, rtol=0), f"State restoration mismatch: {max_error}"
    snapshot = initial_observations(obs, keys)
    if reference is not None:
        compare_initial_observations(snapshot, reference)
    assert not bool(env.is_success()["task"]), "Archived case already successful at time zero"
    frames = []
    reward_sum = 0.0
    reason = "horizon"
    success = False
    started = time.perf_counter()
    for step in range(horizon):
        action = np.asarray(policy(ob=obs))
        assert action.shape == (7,) and np.isfinite(action).all()
        obs, reward, done, _ = env.step(action)
        reward_sum += float(reward)
        success = bool(env.is_success()["task"])
        if capture_frames and (step % video_skip == 0 or success or done):
            frame = np.asarray(env.render(mode="rgb_array", height=512, width=512, camera_name="agentview"))
            assert frame.shape == (512, 512, 3) and frame.dtype == np.uint8
            frames.append(frame.copy())
        if success or done:
            reason = "success" if success else "environment_done"
            break
    assert math.isfinite(reward_sum)
    return {
        "case_id": case["case_id"], "success": int(success),
        "steps": step + 1, "return": reward_sum, "termination": reason,
        "state_restore_max_abs_error": max_error,
        "initial_policy_observation_sha256": array_fingerprint(snapshot),
        "episode_seconds_excluding_reset": time.perf_counter() - started,
    }, snapshot, frames


def dispose_environment(env):
    for _ in range(6):
        closer = getattr(env, "close", None)
        if callable(closer):
            closer()
            return
        env = getattr(env, "env", None)
        if env is None:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("paired_eval_models.json"))
    parser.add_argument("--initial-states", type=Path, default=Path("outputs/baseline_clean_eval_20261102_172658/rollouts.hdf5"))
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2001)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--save-videos", action="store_true", help="Save first two episodes and all failures per checkpoint")
    args = parser.parse_args()
    assert args.horizon > 0 and args.initial_states.is_file()
    assert not args.output_dir.exists(), "Choose a NEW output directory; outputs are never overwritten"
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    selected = args.models or registry["default_models"]
    assert selected and len(set(selected)) == len(selected)
    project = args.registry.resolve().parent
    model_paths = {}
    for label in selected:
        assert label in registry["models"], f"Unknown model: {label}"
        model_paths[label] = (project / registry["models"][label]["path"]).resolve()
        assert model_paths[label].is_file(), f"Checkpoint missing: {model_paths[label]}"
    cases, archive_meta = load_initial_cases(args.initial_states, args.trials)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output_dir / "run_manifest.json"
    manifest = {
        "status": "running", "purpose": "paired clean development evaluation; no training",
        "initial_state_archive": str(args.initial_states.resolve()),
        "initial_state_archive_sha256": sha256_file(args.initial_states),
        "script_sha256": sha256_file(__file__), "registry_sha256": sha256_file(args.registry),
        "selected_models": selected, "trials_per_model": len(cases), "horizon": args.horizon,
        "unique_initial_cases": len({(c["state_sha256"], c["model_xml_sha256"]) for c in cases}),
        "runtime_seed": args.seed, "brightness_condition": "clean; no pixel transformation",
        "cases": [{key: value for key, value in case.items() if key != "initial"} for case in cases],
        "models": {},
        "limits": ["One training seed", "Development cases previously used for baseline evaluation",
                   "Not a final held-out test or brightness robustness evaluation",
                   "Archive may lack episode metadata; model XML, simulator state and initial policy observations are checked",
                   "40-epoch models are diagnostic only, not replacements for primary 50-epoch models"],
    }
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    save_manifest()
    env = None
    try:
        import numpy as np
        import torch
        import robosuite
        import robosuite.macros as macros
        import robomimic.utils.file_utils as FileUtils
        assert torch.cuda.is_available(), "Activate the project virtual environment and check CUDA."
        assert macros.IMAGE_CONVENTION == "opengl", "Restore the original robomimic image convention; do not change global macros for evaluation."
        manifest["runtime"] = {"torch": str(torch.__version__), "numpy": np.__version__,
                               "robosuite": robosuite.__version__, "image_convention": macros.IMAGE_CONVENTION,
                               "gpu": torch.cuda.get_device_name(0)}
        device = torch.device("cuda:0")
        references = {}
        reference_env_meta = None
        reference_keys = None
        all_rows = []
        fieldnames = ["model", "role", "epoch", "case_id", "success", "steps", "return", "termination",
                      "state_restore_max_abs_error", "initial_policy_observation_sha256",
                      "episode_seconds_excluding_reset", "video"]
        with (args.output_dir / "episode_results.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for label in selected:
                entry = registry["models"][label]
                checkpoint_path = model_paths[label]
                policy, checkpoint = FileUtils.policy_from_checkpoint(ckpt_path=str(checkpoint_path), device=device, verbose=False)
                config, _ = FileUtils.config_from_checkpoint(ckpt_dict=checkpoint)
                assert config.train.frame_stack == 1
                assert config.algo.rnn.enabled and not config.algo.rnn.open_loop
                assert not config.algo.gmm.enabled and not config.algo.gaussian.enabled
                assert list(config.observation.modalities.obs.rgb) == ["agentview_image"]
                keys = list(config.observation.modalities.obs.low_dim) + ["agentview_image"]
                assert "object" not in keys
                env_meta = checkpoint["env_metadata"]
                assert env_meta["env_name"] == archive_meta["env_name"] == "Lift"
                if reference_env_meta is None:
                    reference_env_meta = copy.deepcopy(env_meta)
                    reference_keys = keys
                    env, _ = FileUtils.env_from_checkpoint(ckpt_dict=checkpoint, render=False, render_offscreen=True, verbose=False)
                else:
                    assert env_meta == reference_env_meta, "Checkpoint environment metadata differs."
                    assert keys == reference_keys, "Policy observation keys differ."
                manifest["models"][label] = {
                    **entry, "resolved_path": str(checkpoint_path), "sha256": sha256_file(checkpoint_path),
                    "training_seed": int(config.train.seed), "environment_metadata": env_meta,
                }
                save_manifest()
                print(f"START {label} ({entry['role']}): {len(cases)} shared cases", flush=True)
                for case_index, case in enumerate(cases):
                    episode_seed = args.seed + case_index
                    random.seed(episode_seed)
                    np.random.seed(episode_seed)
                    torch.manual_seed(episode_seed)
                    with torch.inference_mode():
                        row, snapshot, frames = evaluate_episode(
                            policy, env, case, keys, args.horizon,
                            reference=references.get(case["case_id"]), capture_frames=args.save_videos)
                    references.setdefault(case["case_id"], snapshot)
                    video_path = ""
                    if args.save_videos and (case_index < 2 or not row["success"]):
                        import imageio
                        from PIL import Image, ImageDraw
                        video_dir = args.output_dir / "videos" / label
                        video_dir.mkdir(parents=True, exist_ok=True)
                        destination = video_dir / f"{case['case_id']}_success{row['success']}.mp4"
                        with imageio.get_writer(str(destination), fps=4) as video:
                            for frame in frames:
                                annotated = Image.fromarray(frame)
                                draw = ImageDraw.Draw(annotated)
                                draw.rectangle((0, 0, 510, 25), fill="white")
                                draw.text((8, 6), f"{label} / {case['case_id']} / success={row['success']}", fill="black")
                                video.append_data(np.asarray(annotated))
                        video_path = str(destination.relative_to(args.output_dir))
                    row = {"model": label, "role": entry["role"], "epoch": entry["epoch"], **row, "video": video_path}
                    writer.writerow(row)
                    stream.flush()
                    all_rows.append(row)
                    print(f"[{label}] {case_index+1}/{len(cases)} {case['case_id']}: success={row['success']} steps={row['steps']} initial_state_error={row['state_restore_max_abs_error']:.2g}", flush=True)
                del policy, checkpoint
                torch.cuda.empty_cache()
        summary = {
            "status": "completed", "condition": "clean", "runtime_seed": args.seed,
            "trials_per_model": len(cases), "source_archive_sha256": manifest["initial_state_archive_sha256"],
            "initial_state_and_policy_input_checks": "passed for every checkpoint/case",
            "models": {}, "paired_success_counts": {}, "limits": manifest["limits"],
        }
        for label in selected:
            rows = [row for row in all_rows if row["model"] == label]
            summary["models"][label] = {
                "role": registry["models"][label]["role"], "epoch": registry["models"][label]["epoch"],
                "successes": sum(row["success"] for row in rows), "trials": len(rows),
                "success_rate": float(np.mean([row["success"] for row in rows])),
                "mean_steps_all_trials": float(np.mean([row["steps"] for row in rows])),
                "failed_cases": [row["case_id"] for row in rows if not row["success"]],
            }
        by_case = {label: {r["case_id"]: r["success"] for r in all_rows if r["model"] == label} for label in selected}
        for i, left in enumerate(selected):
            for right in selected[i + 1:]:
                counts = {"both_success": 0, "left_only_success": 0, "right_only_success": 0, "both_failure": 0}
                for case in cases:
                    a, b = by_case[left][case["case_id"]], by_case[right][case["case_id"]]
                    name = "both_success" if a and b else "left_only_success" if a else "right_only_success" if b else "both_failure"
                    counts[name] += 1
                summary["paired_success_counts"][f"{left}__vs__{right}"] = counts
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        manifest["status"] = "completed"
        save_manifest()
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        save_manifest()
        raise
    finally:
        if env is not None:
            dispose_environment(env)


if __name__ == "__main__":
    main()
