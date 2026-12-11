"""Small headless Lift reset/step/RGB check, not a learned-policy experiment."""
import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "result.json"
    if report_path.exists():
        parser.error("result exists; choose another output directory")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    report = {"experiment": "environment_smoke_only", "trained_policy": False,
              "mujoco_gl": os.environ.get("MUJOCO_GL")}
    env = None
    started = time.perf_counter()
    try:
        import numpy as np
        import robosuite
        from PIL import Image
        env = robosuite.make(
            "Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=True,
            use_camera_obs=True, camera_names=["agentview"], camera_heights=84,
            camera_widths=84, use_object_obs=False, control_freq=20, horizon=20,
        )
        obs = env.reset()
        image = np.asarray(obs["agentview_image"])
        Image.fromarray(image).save(args.output_dir / "initial.png")
        for _ in range(3):
            obs, _, _, _ = env.step(np.zeros(env.action_dim))
        image = np.asarray(obs["agentview_image"])
        Image.fromarray(image).save(args.output_dir / "after_three_zero_actions.png")
        finite = bool(np.isfinite(image).all())
        report.update(
            status="passed" if image.shape == (84, 84, 3) and finite and image.std() > 1 else "failed",
            image_shape=list(image.shape), image_dtype=str(image.dtype),
            pixel_min=int(image.min()), pixel_max=int(image.max()),
            pixel_std=float(image.std()), finite_pixels=finite,
            action_dimension=int(env.action_dim),
            environment_success_flag=bool(env._check_success()),
            note="Zero actions only. Success flag is not a policy success-rate measurement.",
        )
    except Exception as exc:
        report.update(status="failed", error="{}: {}".format(type(exc).__name__, exc))
    finally:
        if env is not None:
            env.close()
    report["elapsed_seconds"] = time.perf_counter() - started
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
