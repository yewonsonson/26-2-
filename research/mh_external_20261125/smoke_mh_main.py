"""Run MH main-evaluation smoke checks in separate Python processes.

Separating offline policy inference from MuJoCo rollouts prevents cross-phase
global state from obscuring the simulator reset check.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
import sys

import numpy as np

import evaluate_mh_main as ev
import prepare_and_probe_mh as probe
import shared_validation as common

HERE = Path(__file__).resolve().parent
PROJECT = Path.cwd().resolve()
POINTER = PROJECT / ev.POINTER


def context(torch, FileUtils, ObsUtils):
    probe_root, _, registry, report = ev.current_probe(PROJECT)
    assert POINTER.exists(), "Run prepare first"
    root = Path(POINTER.read_text(encoding="utf-8").strip()).resolve()
    runtime = ev.get_runtime(torch, ObsUtils)
    plan = ev.check(root, PROJECT, registry, report, runtime)
    assert plan["probe_root"] == str(probe_root)
    return root, plan, registry, runtime


def mse_smoke(root, plan, registry, runtime, torch, FileUtils, ObsUtils):
    path = root / "smoke_mse_completed.json"
    if path.exists():
        result = common.read(path)
        assert result["status"] == "completed"
        assert result["plan_sha256"] == common.sha(root / "plan.json")
        assert result["runtime"] == runtime and len(result["checks"]) == 42
        print("MH_MSE_SMOKE_ALREADY_PASSED", flush=True)
        return
    demos = plan["demos"][:2]
    cache = ev.load_cache(root / "mh_rendered_observations.hdf5", demos)
    windows = common.make_windows(demos, [len(cache[n]["actions"]) for n in demos], ev.SEQUENCE)
    windows = [windows[0], next(w for w in windows if w["demo"] == demos[1])]
    checks = []
    for model in registry["models"]:
        for name, factor in ev.FACTORS:
            policy, ckpt = common.load_policy(model, torch, FileUtils)
            try:
                raw, target, lengths = common.window_arrays(cache, windows)
                raw = ev.transform(raw, factor)
                prediction = common.predict(policy, raw, torch, ObsUtils)
                assert prediction.shape == target.shape and np.isfinite(prediction).all()
                agreement = common.agreement(policy, raw, prediction, lengths, torch)
                checks.append(dict(model_id=model["model_id"], factor_name=name, factor=factor,
                    batch_vs_rollout_max_abs_error=agreement, finite_predictions=True,
                    checkpoint_sha256=model["checkpoint_sha256"]))
                print(f"MH_MSE_SMOKE_PROGRESS: {len(checks)}/42 {model['model_id']} {name}", flush=True)
            finally:
                del policy, ckpt
                gc.collect(); torch.cuda.empty_cache()
    assert len(checks) == 42
    common.write(path, dict(status="completed", plan_sha256=common.sha(root / "plan.json"),
        runtime=runtime, checks=checks, finished_utc=common.now()))
    print("MH_MSE_SMOKE_PASSED: 42 inference checks; task rollouts are a separate process.", flush=True)


def rollout_smoke(root, plan, registry, runtime, torch, FileUtils):
    path = root / "smoke_rollout_completed.json"
    if path.exists():
        result = common.read(path)
        assert result["status"] == "completed"
        assert result["plan_sha256"] == common.sha(root / "plan.json")
        assert result["runtime"] == runtime and len(result["rollouts"]) == 12
        print("MH_ROLLOUT_SMOKE_ALREADY_PASSED", flush=True)
        return
    demos = plan["demos"][:2]
    cache = ev.load_cache(root / "mh_rendered_observations.hdf5", demos)
    chosen = [m for m in registry["models"] if m["model_id"] in
              ("noaug_seed1", "shuffled_seed1", "darkening_seed1")]
    assert len(chosen) == 3
    rows = []
    with __import__("h5py").File(probe.SOURCE, "r") as source:
        for model in chosen:
            policy, ckpt = common.load_policy(model, torch, FileUtils)
            try:
                assert ckpt["env_metadata"] == common.read(HERE / "expected_environment_metadata.json")
                for demo in demos:
                    for mode, factor in ev.FACTORS:
                        env = None
                        try:
                            # A fresh simulator per smoke episode isolates each
                            # recorded MH model XML / episode metadata.
                            env, _ = FileUtils.env_from_checkpoint(
                                ckpt_dict=copy.deepcopy(ckpt), render=False,
                                render_offscreen=True, verbose=False)
                            torch.manual_seed(ev.CASE_SEED + plan["demos"].index(demo))
                            print(f"MH_ROLLOUT_SMOKE_BEFORE: {model['model_id']} {demo} {mode}", flush=True)
                            result = ev.rollout(policy, env, source["data"][demo],
                                                {"demo": demo}, factor, cache[demo]["obs"])
                            row = dict(model_id=model["model_id"], demo=demo,
                                factor_name=mode, factor=factor, **result)
                            rows.append(row)
                            print(f"MH_ROLLOUT_SMOKE_AFTER: {model['model_id']} {demo} {mode} "
                                  f"steps={row['steps']} success={row['success']}", flush=True)
                        finally:
                            probe.dispose(env)
            finally:
                del policy, ckpt
                gc.collect(); torch.cuda.empty_cache()
    assert len(rows) == 12
    common.write(path, dict(status="completed", plan_sha256=common.sha(root / "plan.json"),
        runtime=runtime, rollouts=rows, finished_utc=common.now(),
        interpretation="12 technical smoke episodes only; not a success-rate result"))
    print("MH_ROLLOUT_SMOKE_PASSED: 12 episodes; outcomes are not main performance results.", flush=True)


def finalize(root, runtime):
    mse = common.read(root / "smoke_mse_completed.json")
    roll = common.read(root / "smoke_rollout_completed.json")
    plan_hash = common.sha(root / "plan.json")
    assert mse["status"] == roll["status"] == "completed"
    assert mse["plan_sha256"] == roll["plan_sha256"] == plan_hash
    assert mse["runtime"] == roll["runtime"] == runtime
    assert len(mse["checks"]) == 42 and len(roll["rollouts"]) == 12
    common.write(root / "smoke_completed.json", dict(status="completed", plan_sha256=plan_hash,
        runtime=runtime, mse_smoke=mse, rollout_smoke=roll,
        interpretation="Technical smoke only; no MH main MSE or success-rate results"))
    print("MH_MAIN_SMOKE_PASSED: 42 inference checks and 12 isolated rollout episodes; main NOT run.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("mse", "rollout", "finalize"))
    p.add_argument("--project", type=Path, default=Path.cwd())
    args = p.parse_args()
    global PROJECT, POINTER
    PROJECT = args.project.resolve(); POINTER = PROJECT / ev.POINTER
    assert Path(sys.prefix).resolve() == PROJECT / ".venv"
    import torch
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.obs_utils as ObsUtils
    assert torch.cuda.is_available(); common.configure_precision(torch)
    root, plan, registry, runtime = context(torch, FileUtils, ObsUtils)
    if args.phase == "mse": mse_smoke(root, plan, registry, runtime, torch, FileUtils, ObsUtils)
    elif args.phase == "rollout": rollout_smoke(root, plan, registry, runtime, torch, FileUtils)
    else: finalize(root, runtime)


if __name__ == "__main__": main()
