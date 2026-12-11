"""Evaluate frozen PH-trained BC-RNNs on the public MH Lift corpus.

This is a held-out demonstration-corpus evaluation, not a lighting benchmark.
No training or checkpoint selection is performed here.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
from datetime import datetime
import zipfile

import numpy as np
import h5py
import prepare_and_probe_mh as probe
import shared_validation as common
from sensitivity_helpers import transform

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source/lift_mh_raw_v15.hdf5"
PROJECT_POINTER = "outputs/mh_external_latest.txt"
POINTER = "outputs/mh_external_main_latest.txt"
FACTORS = (("native", 1.0), ("dark_input", 0.8))
OBS_SHAPES = dict(agentview_image=(84, 84, 3), robot0_eef_pos=(3,), robot0_eef_quat=(4,), robot0_gripper_qpos=(2,))
HORIZON = 400
SEQUENCE = 10
BATCH = 8
CASE_SEED = 74112500
ORDER_SEED = 74112501
TOL = 1e-10
STOP = False


def dispose(env):
    probe.dispose(env)


def current_probe(project):
    root = Path((project / PROJECT_POINTER).read_text(encoding="utf-8").strip()).resolve()
    assert root.parent == project / "outputs" and root.name.startswith("mh_external_")
    plan, registry = probe.preflight(root, project)
    report = common.read(root / "compatibility_report.json")
    report["_path"] = str(root / "compatibility_report.json")
    assert report["status"] == "passed" and len(report["inference_checks"]) == 42
    assert len(report["short_executions"]) == 12
    return root, plan, registry, report


def get_runtime(torch, ObsUtils):
    import robosuite
    import robosuite.macros as macros
    value = common.runtime_fingerprint(torch, ObsUtils)
    expected = common.read(HERE / "common_validation_runtime.json")
    assert value == expected, "GPU/runtime differs from frozen PH evaluation runtime"
    assert robosuite.__version__ == "1.5.1" and macros.IMAGE_CONVENTION == "opengl"
    return dict(common_runtime=value, robosuite=robosuite.__version__, image_convention=macros.IMAGE_CONVENTION)


def source_demos():
    spec = common.read(HERE / "dataset_spec.json")
    return list(spec["primary_demos"])


def make_windows(names, lengths):
    result = []
    for name, length in zip(names, lengths):
        for start in range(0, length, SEQUENCE):
            result.append(dict(demo=name, start=start, length=min(SEQUENCE, length - start)))
    return result


def write_plan(root, project, registry, probe_root, report, runtime=None):
    demos = source_demos()
    with h5py.File(SOURCE, "r") as f:
        lengths = [len(f["data"][name]["actions"]) for name in demos]
        states = [f["data"][name]["states"][0] for name in demos]
    assert len(demos) == 100 and sum(lengths) == 7228
    plan = dict(
        status="frozen_before_MH_main_performance",
        created_utc=common.now(), project=str(project),
        evaluator_sha256=common.sha(__file__), helper_sha256=common.sha(common.__file__),
        probe_package_sha256=common.sha(HERE / "prepare_and_probe_mh.py"),
        probe_root=str(probe_root), probe_report_sha256=common.sha(probe_root / "compatibility_report.json"),
        registry_sha256=common.sha(registry_path := HERE / "model_registry.json"),
        source_sha256=common.sha(SOURCE), source_bytes=SOURCE.stat().st_size,
        repository="robomimic/robomimic_datasets", revision=common.read(HERE / "dataset_spec.json")["revision"],
        source_path="v1.5/lift/mh/demo_v15.hdf5", mask="better", demos=demos,
        demo_lengths=dict(zip(demos, lengths)), real_frames=sum(lengths), action_dim=7,
        model_ids=[m["model_id"] for m in registry["models"]], models=21,
        conditions=[dict(name=n, factor=f) for n, f in FACTORS],
        mse_protocol=dict(sequence_length=SEQUENCE, stride=SEQUENCE, batch_size=BATCH,
            rnn_state="reset to zero for each disjoint 10-frame chunk; no crossing demo boundaries",
            padding="repeat final frame/action for incomplete final chunk; exclude padded positions",
            denominator="7228 actual frames x 7 action dimensions = 50596 scalar errors",
            frames=7228, action_components=7, scalar_errors=50596),
        success_protocol=dict(initial_states=100, max_steps=HORIZON,
            success="robosuite Lift task success (cube center > table + 0.04 m)",
            policy_controls_closed_loop=True, factor_application="apply RGB x factor to each live agentview observation"),
        expected_mse_pairs=42, expected_rollouts=21 * 100 * 2,
        demo_identity=[dict(demo=n, frames=length, initial_state_sha256=hashlib.sha256(np.asarray(s).tobytes()).hexdigest())
                       for n, length, s in zip(demos, lengths, states)],
        trial_plan=[], runtime=runtime,
        limits=["MH is a separate public demonstration corpus relative to PH, not a canonical hidden benchmark test split",
                "MH raw file has states/actions/XML; RGB observations are rendered from simulator states",
                "dark_input is a researcher-defined pixel transform, not a public lighting benchmark",
                "400 steps matches the previous project protocol; this is not exact reproduction of the MH 500-step registry horizon",
                "MSE measures agreement with human MH actions; task success measures closed-loop task completion",
                "No training, model selection, or threshold tuning on MH results"])
    rng = random.Random(ORDER_SEED)
    trials = []
    for model in registry["models"]:
        for idx, demo in enumerate(demos):
            for mode, factor in FACTORS:
                trials.append(dict(trial_id=f'{model["model_id"]}__{demo}__{mode}',
                    model_id=model["model_id"], condition=model["condition"], seed=model["seed"],
                    demo=demo, case_index=idx, factor_name=mode, factor=factor,
                    rollout_seed=CASE_SEED + idx, phase="main"))
    rng.shuffle(trials)
    assert len(trials) == len({r["trial_id"] for r in trials}) == 4200
    plan["trial_plan"] = trials
    common.write(root / "plan.json", plan)


def prepare(project, torch, FileUtils, ObsUtils):
    project = Path(project).resolve()
    probe_root, _, registry, report = current_probe(project)
    runtime = get_runtime(torch, ObsUtils)
    pointer = project / POINTER
    if pointer.exists():
        root = Path(pointer.read_text(encoding="utf-8").strip()).resolve()
        check(root, project, registry, report, runtime)
        print(f"MH_MAIN_ALREADY_PREPARED: {root}", flush=True)
        return
    root = project / "outputs" / f'mh_external_main_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    root.mkdir(parents=True, exist_ok=False)
    (root / "registry.json").write_bytes((HERE / "model_registry.json").read_bytes())
    write_plan(root, project, registry, probe_root, report, runtime)
    plan = common.read(root / "plan.json")
    cache_path = root / "mh_rendered_observations.hdf5"
    policy, ckpt = common.load_policy(registry["models"][0], torch, FileUtils)
    env = None
    keys = list(registry["models"][0]["config_content"]["observation"]["modalities"]["obs"]["low_dim"])
    keys += list(registry["models"][0]["config_content"]["observation"]["modalities"]["obs"]["rgb"])
    assert keys == ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "agentview_image"]
    fingerprint = hashlib.sha256()
    try:
        env, _ = FileUtils.env_from_checkpoint(ckpt_dict=copy.deepcopy(ckpt), render=False,
                                               render_offscreen=True, verbose=False)
        with h5py.File(SOURCE, "r") as source, h5py.File(cache_path.with_suffix(".partial.hdf5"), "w") as dest:
            for demo_i, name in enumerate(plan["demos"], 1):
                g = source["data"][name]
                actions = np.asarray(g["actions"][:], dtype=np.float32)
                states = g["states"]
                out = dest.create_group(name)
                out.create_dataset("actions", data=actions, compression="lzf")
                obs_groups = {k: out.create_dataset(k, shape=(len(actions),) + OBS_SHAPES[k],
                    dtype=np.uint8 if k == "agentview_image" else np.float32,
                    chunks=(1,) + OBS_SHAPES[k], compression="lzf") for k in keys}
                model_xml = probe.text(g.attrs["model_file"])
                ep_meta = probe.text(g.attrs["ep_meta"]) if "ep_meta" in g.attrs else "{}"
                for t in range(len(actions)):
                    state = dict(states=states[t])
                    if t == 0:
                        state.update(model=model_xml, ep_meta=ep_meta)
                    raw, restore_error = probe.restore(env, state)
                    assert restore_error <= TOL
                    for k in keys: obs_groups[k][t] = raw[k]
                for k in ["actions", *keys]:
                    arr = np.ascontiguousarray(out[k][:])
                    fingerprint.update(f"{name}/{k}/{arr.dtype}/{arr.shape}".encode())
                    fingerprint.update(arr.tobytes())
                out.attrs["model_xml"] = model_xml
                out.attrs["ep_meta"] = ep_meta
                print(f"MH_MAIN_RENDER_PROGRESS: {demo_i}/100 {name} frames={len(actions)}", flush=True)
        os.replace(cache_path.with_suffix(".partial.hdf5"), cache_path)
    finally:
        dispose(env); del policy, ckpt; gc.collect(); torch.cuda.empty_cache()
    plan["cache_sha256"] = common.sha(cache_path)
    plan["cache_content_sha256"] = fingerprint.hexdigest()
    plan["status"] = "frozen_before_MH_main_performance"
    plan["cache_created_utc"] = common.now()
    common.write(root / "plan.json", plan)
    pointer.write_text(str(root) + "\n", encoding="utf-8")
    print(f"MH_MAIN_DATA_FROZEN: 100 demos / 7228 frames; 42 MSE pairs and 4200 rollouts planned. No performance results yet. {root}", flush=True)


def preflight(root, project, registry, report, runtime):
    root = Path(root).resolve()
    assert root.parent == project / "outputs" and root.name.startswith("mh_external_main_")
    plan = common.read(root / "plan.json")
    assert plan["status"] == "frozen_before_MH_main_performance"
    assert plan["evaluator_sha256"] == common.sha(__file__)
    assert plan["helper_sha256"] == common.sha(common.__file__)
    assert plan["registry_sha256"] == common.sha(root / "registry.json") == common.sha(HERE / "model_registry.json")
    assert plan["source_sha256"] == common.sha(SOURCE)
    assert plan["probe_report_sha256"] == common.sha(Path(plan["probe_root"]) / "compatibility_report.json") == common.sha(Path(report["_path"]))
    assert plan["runtime"] == runtime
    assert len(plan["trial_plan"]) == 4200 and plan["expected_mse_pairs"] == 42
    assert common.sha(root / "mh_rendered_observations.hdf5") == plan["cache_sha256"]
    return plan


def check(root, project, registry, report, runtime):
    plan = preflight(root, project, registry, report, runtime)
    with h5py.File(root / "mh_rendered_observations.hdf5", "r") as f:
        assert set(f.keys()) == set(plan["demos"]) and len(f) == 100
        assert sum(len(f[n]["actions"]) for n in plan["demos"]) == 7228
        for n in plan["demos"]:
            assert f[n]["agentview_image"].shape == (len(f[n]["actions"]),84,84,3)
            assert f[n]["agentview_image"].dtype == np.dtype("uint8")
            assert set(np.unique(f[n]["actions"][:,6])) == {-1.0,1.0}
    print("MH_MAIN_FILES_CHECK_PASSED: cache, 100 demos, 7228 frames, 4200 unique trial IDs; performance NOT run.", flush=True)
    return plan


def load_cache(path, demos):
    result = {}
    with h5py.File(path, "r") as f:
        for name in demos:
            g=f[name]
            result[name]=dict(actions=g["actions"][:],obs={k:g[k][:] for k in
                ["robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos","agentview_image"]})
    return result


def mse_one(root, model, factor_name, factor, plan, cache, torch, FileUtils, ObsUtils):
    path=root/"mse"/f'{model["model_id"]}__{factor_name}.json'
    data_path=root/"mse_predictions"/f'{model["model_id"]}__{factor_name}.npz'
    if path.exists():
        row=common.read(path)
        assert row["status"]=="completed" and row["plan_sha256"]==common.sha(root/"plan.json")
        assert row["checkpoint_sha256"]==model["checkpoint_sha256"] and common.sha(data_path)==row["prediction_sha256"]
        print(f'MH_MSE_VERIFIED_SKIP: {model["model_id"]} {factor_name}',flush=True)
        return row
    path.parent.mkdir(exist_ok=True);data_path.parent.mkdir(exist_ok=True)
    windows=common.make_windows(plan["demos"],[plan["demo_lengths"][n] for n in plan["demos"]],SEQUENCE)
    pred_by_demo={n:np.full((plan["demo_lengths"][n],7),np.nan,dtype=np.float32) for n in plan["demos"]}
    visited={n:np.zeros(plan["demo_lengths"][n],dtype=np.uint8) for n in plan["demos"]}
    policy,ckpt=common.load_policy(model,torch,FileUtils)
    sse=np.zeros(7,dtype=np.float64);frames=0;agreement_error=0.
    try:
        for offset in range(0,len(windows),BATCH):
            batch=windows[offset:offset+BATCH]
            raw,target,lengths=common.window_arrays(cache,batch)
            raw=transform(raw,factor)
            pred=common.predict(policy,raw,torch,ObsUtils)
            assert pred.shape==target.shape and np.isfinite(pred).all()
            if offset==0:agreement_error=common.agreement(policy,raw,pred,lengths,torch)
            err,count=common.squared_error(pred,target,lengths);sse+=err;frames+=count
            for b,w in enumerate(batch):
                sl=slice(w["start"],w["start"]+w["length"])
                assert not visited[w["demo"]][sl].any()
                pred_by_demo[w["demo"]][sl]=pred[b,:w["length"]]
                visited[w["demo"]][sl]+=1
        assert frames==7228 and all(np.all(v==1) for v in visited.values())
        prediction=np.concatenate([pred_by_demo[n] for n in plan["demos"]])
        target=np.concatenate([cache[n]["actions"] for n in plan["demos"]])
        exact=((prediction.astype(np.float64)-target.astype(np.float64))**2).sum(axis=0)
        assert np.allclose(exact,sse,rtol=1e-12,atol=1e-9)
        np.savez_compressed(data_path,predictions=prediction,targets=target,
            demo_ids=np.concatenate([np.repeat(n,len(cache[n]["actions"])) for n in plan["demos"]]),
            frame_indices=np.concatenate([np.arange(len(cache[n]["actions"])) for n in plan["demos"]]))
        row=dict(status="completed",model_id=model["model_id"],condition=model["condition"],seed=model["seed"],
            factor_name=factor_name,factor=factor,frames=frames,action_components=7,scalar_errors=frames*7,
            squared_error_by_action=exact.tolist(),mse=float(exact.sum()/(frames*7)),
            batch_vs_rollout_max_abs_error=agreement_error,checkpoint_sha256=model["checkpoint_sha256"],
            plan_sha256=common.sha(root/"plan.json"),prediction_sha256=common.sha(data_path),finished_utc=common.now())
        common.write(path,row)
    finally:
        del policy,ckpt;gc.collect();torch.cuda.empty_cache()
    print(f'MH_MSE_COMPLETED: {model["model_id"]} {factor_name} mse={row["mse"]:.8f}',flush=True)
    return row


def validate_trial(row, trial, plan_hash, model_hash):
    assert all(row.get(k)==v for k,v in trial.items())
    assert row["status"]=="completed" and row["plan_sha256"]==plan_hash and row["checkpoint_sha256"]==model_hash
    assert row["success"] in (0,1) and type(row["success"]) is int
    assert 1<=row["steps"]<=HORIZON
    assert row["termination"]==("success" if row["success"] else "horizon")
    if not row["success"]:assert row["steps"]==HORIZON
    assert row["state_restore_max_abs_error"]<=TOL


def rollout(policy, env, group, trial, factor, reference):
    state=probe.state_for(group,0);policy.start_episode()
    raw=env.reset_to(copy.deepcopy(state))
    restored=np.asarray(env.get_state()["states"],dtype=np.float64)
    error=float(np.max(np.abs(restored-np.asarray(state["states"],dtype=np.float64))))
    assert error<=TOL and not env.is_success()["task"]
    robot_error=0.0
    for key in ("robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos"):
        expected = np.asarray(reference[key][0])
        actual = np.asarray(raw[key])
        assert expected.shape == actual.shape == OBS_SHAPES[key], f"Invalid initial observation shape: {key}"
        # The observation cache is stored in float32. Compare at that precision
        # while retaining the independent full-precision state restoration check.
        diff = float(np.max(np.abs(actual.astype(expected.dtype) - expected)))
        assert diff <= TOL, f"MH initial robot observation differs from frozen rendering: {key} {diff}"
        robot_error = max(robot_error, diff)
    expected_rgb = np.asarray(reference["agentview_image"][0])
    actual_rgb = np.asarray(raw["agentview_image"])
    assert expected_rgb.shape == actual_rgb.shape == OBS_SHAPES["agentview_image"]
    image_delta = np.abs(actual_rgb.astype(np.int16) - expected_rgb.astype(np.int16))
    rgb_max=int(image_delta.max());rgb_fraction=float(np.any(image_delta>0,axis=-1).mean())
    assert rgb_max<=1 and rgb_fraction<=.001,"MH initial RGB differs from frozen rendering"
    start=time.perf_counter()
    for step in range(HORIZON):
        obs={k:raw[k] for k in ["robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos","agentview_image"]}
        obs=transform(obs,factor)
        with torch_context(policy):
            action=np.asarray(policy(ob=obs))
        assert action.shape==(7,) and np.isfinite(action).all()
        raw,reward,done,_=env.step(action)
        assert np.isfinite(reward) and np.asarray(raw["agentview_image"]).shape==(84,84,3)
        success=bool(env.is_success()["task"])
        if success:break
        assert not done,"Unexpected early environment termination; technical error, not policy failure"
    return dict(success=int(success),steps=step+1,termination="success" if success else "horizon",
        state_restore_max_abs_error=error,initial_robot_max_abs_error=robot_error,
        initial_rgb_max_channel_difference=rgb_max,initial_rgb_changed_pixel_fraction=rgb_fraction,
        episode_seconds_excluding_reset=time.perf_counter()-start)


def torch_context(policy):
    # robomimic RolloutPolicy owns a torch policy; use the global no-grad equivalent.
    import torch
    return torch.inference_mode()


def existing_trials(root, plan, registry, require_all=False):
    folder=root/"trials";folder.mkdir(exist_ok=True)
    expected={x["trial_id"] for x in plan["trial_plan"]}
    existing={p.stem for p in folder.glob("*.json")}
    assert existing<=expected
    byid={x["model_id"]:x for x in registry["models"]};rows=[]
    for trial in plan["trial_plan"]:
        p=folder/f'{trial["trial_id"]}.json'
        if p.exists():
            row=common.read(p);validate_trial(row,trial,common.sha(root/"plan.json"),byid[trial["model_id"]]["checkpoint_sha256"]);rows.append(row)
    if require_all:assert len(rows)==4200
    return rows


def run_smoke(root, plan, registry, cache, torch, FileUtils, ObsUtils):
    gate=root/"smoke_completed.json"
    if gate.exists():
        g=common.read(gate);assert g["status"]=="completed" and g["plan_sha256"]==common.sha(root/"plan.json")
        print("MH_MAIN_SMOKE_ALREADY_PASSED",flush=True);return
    small={n:cache[n] for n in plan["demos"][:2]}
    windows=common.make_windows(plan["demos"][:2],[len(small[n]["actions"]) for n in plan["demos"][:2]],SEQUENCE)
    windows=[windows[0],next(w for w in windows if w["demo"]==plan["demos"][1])]
    for model in registry["models"]:
        for name,factor in FACTORS:
            policy,ckpt=common.load_policy(model,torch,FileUtils)
            try:
                raw,target,lengths=common.window_arrays(small,windows)
                pred=common.predict(policy,transform(raw,factor),torch,ObsUtils)
                assert pred.shape==target.shape and np.isfinite(pred).all()
                common.agreement(policy,transform(raw,factor),pred,lengths,torch)
            finally:del policy,ckpt;gc.collect();torch.cuda.empty_cache()
    chosen=[m for m in registry["models"] if m["model_id"] in ("noaug_seed1","shuffled_seed1","darkening_seed1")]
    cases=plan["demos"][:2]
    rows=[]
    with h5py.File(SOURCE,"r") as source:
        for model in chosen:
            policy,ckpt=common.load_policy(model,torch,FileUtils);env=None
            try:
                env,_=FileUtils.env_from_checkpoint(ckpt_dict=copy.deepcopy(ckpt),render=False,render_offscreen=True,verbose=False)
                for demo in cases:
                    for mode,factor in FACTORS:
                        torch.manual_seed(CASE_SEED+plan["demos"].index(demo))
                        rows.append(dict(model_id=model["model_id"],demo=demo,factor_name=mode,
                            **rollout(policy,env,source["data"][demo],{"demo":demo},factor,small[demo]["obs"])) )
            finally:dispose(env);del policy,ckpt;gc.collect();torch.cuda.empty_cache()
    assert len(rows)==12 and all(r["steps"]<=HORIZON for r in rows)
    common.write(gate,dict(status="completed",plan_sha256=common.sha(root/"plan.json"),
        mse_smoke="21 frozen models x 2 factors x 2 MH windows passed finite/RNN checks",
        full_rollout_smoke=rows,finished_utc=common.now()))
    print("MH_MAIN_SMOKE_PASSED: 42 MSE smoke pairs and 12 full rollouts; policy failures allowed; 4200 main trials NOT run.",flush=True)


def run_main(root, plan, registry, cache, torch, FileUtils, ObsUtils):
    gate=common.read(root/"smoke_completed.json")
    assert gate["status"]=="completed" and gate["plan_sha256"]==common.sha(root/"plan.json")
    mse_rows=[]
    for model in registry["models"]:
        for name,factor in FACTORS:
            mse_rows.append(mse_one(root,model,name,factor,plan,cache,torch,FileUtils,ObsUtils))
    done={r["trial_id"] for r in existing_trials(root,plan,registry,False)}
    by_model={m["model_id"]:m for m in registry["models"]}
    global STOP
    STOP=False
    signal.signal(signal.SIGINT, request_stop)
    with h5py.File(SOURCE,"r") as source:
        for model in registry["models"]:
            if STOP:break
            model_trials=[t for t in plan["trial_plan"] if t["model_id"]==model["model_id"]]
            remaining=[t for t in model_trials if t["trial_id"] not in done]
            if not remaining:continue
            policy,ckpt=common.load_policy(model,torch,FileUtils);env=None
            try:
                env,_=FileUtils.env_from_checkpoint(ckpt_dict=copy.deepcopy(ckpt),render=False,render_offscreen=True,verbose=False)
                assert ckpt["env_metadata"] == common.read(HERE / "expected_environment_metadata.json")
                for trial in remaining:
                    if STOP:break
                    try:
                        torch.manual_seed(trial["rollout_seed"]);np.random.seed(trial["rollout_seed"]);random.seed(trial["rollout_seed"])
                        mode_factor=dict(FACTORS)[trial["factor_name"]]
                        with torch.inference_mode():result=rollout(policy,env,source["data"][trial["demo"]],trial,mode_factor,cache[trial["demo"]]["obs"])
                        row=dict(trial,**result,status="completed",recorded_utc=common.now(),
                            plan_sha256=common.sha(root/"plan.json"),checkpoint_sha256=model["checkpoint_sha256"])
                        validate_trial(row,trial,common.sha(root/"plan.json"),model["checkpoint_sha256"])
                        path=root/"trials"/f'{trial["trial_id"]}.json';path.parent.mkdir(exist_ok=True);assert not path.exists()
                        common.write(path,row);done.add(trial["trial_id"])
                    except BaseException as exc:
                        common.write(root/"errors"/f'{trial["trial_id"]}.json',dict(status="technical_error",trial=trial,
                            error=f"{type(exc).__name__}: {exc}",not_a_policy_failure=True));raise
                    print(f'MH_MAIN_PROGRESS: {len(done)}/4200 {trial["trial_id"]} success={row["success"]} steps={row["steps"]}',flush=True)
                    common.write(root/"progress.json",dict(status="running",completed_rollouts=len(done),planned_rollouts=4200,
                        completed_mse_pairs=sum(1 for p in (root/"mse").glob("*.json") if common.read(p).get("status")=="completed"),
                        plan_sha256=common.sha(root/"plan.json")))
            finally:dispose(env);del policy,ckpt;gc.collect();torch.cuda.empty_cache()
            if STOP:break
    if len(done)<4200:
        common.write(root/"progress.json",dict(status="paused",completed_rollouts=len(done),planned_rollouts=4200,
            plan_sha256=common.sha(root/"plan.json")))
        print(f"MH_MAIN_PAUSED: {len(done)}/4200 trials saved; rerun main to resume.",flush=True)
        return
    rows=existing_trials(root,plan,registry,True)
    collect(root,plan,registry,mse_rows)
    print("MH_MAIN_COMPLETED: 42 MSE pairs and 4200/4200 rollouts.",flush=True)


def request_stop(signum, frame):
    global STOP
    if STOP:raise KeyboardInterrupt("Stop requested twice")
    STOP=True
    print("STOP_REQUESTED: finish current rollout, save it, then pause.",flush=True)


def collect(root,plan,registry,mse_rows=None):
    import statistics
    mse_rows=mse_rows or [common.read(p) for p in sorted((root/"mse").glob("*.json"))]
    assert len(mse_rows)==42 and all(r["status"]=="completed" for r in mse_rows)
    rollouts=existing_trials(root,plan,registry,True)
    model_rows=[];condition_rows=[]
    for model in registry["models"]:
        for mode,_ in FACTORS:
            rr=[r for r in rollouts if r["model_id"]==model["model_id"] and r["factor_name"]==mode]
            assert len(rr)==100 and len({r["demo"] for r in rr})==100
            model_rows.append(dict(model_id=model["model_id"],condition=model["condition"],seed=model["seed"],
                factor_name=mode,trials=100,successes=sum(r["success"] for r in rr),success_rate=sum(r["success"] for r in rr)/100))
    for cond in sorted({m["condition"] for m in registry["models"]}):
        for mode,_ in FACTORS:
            rr=[r for r in model_rows if r["condition"]==cond and r["factor_name"]==mode]
            condition_rows.append(dict(condition=cond,factor_name=mode,n_training_seeds=3,
                mean_success_rate=statistics.mean(r["success_rate"] for r in rr),
                seed_sample_sd=statistics.stdev(r["success_rate"] for r in rr)))
    common.write(root/"summary.json",dict(status="completed",plan_sha256=common.sha(root/"plan.json"),
        mse=mse_rows,model_success_rates=model_rows,condition_success_rates=condition_rows,
        interpretation="Public MH better-100 demonstrations; predictions against MH expert actions; closed-loop task success from MH initial states; no MH training"))
    for name,rows in [("mse.csv",mse_rows),("model_success_rates.csv",model_rows),("condition_success_rates.csv",condition_rows)]:
        with (root/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    target=Path(plan["project"])/"outputs/mh_external_main_latest.zip";partial=target.with_suffix(".partial.zip")
    with zipfile.ZipFile(partial,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.name!="mh_rendered_observations.hdf5":z.write(p,(Path(root.name)/p.relative_to(root)).as_posix())
        for name in ("evaluate_mh_main.py","prepare_and_probe_mh.py","shared_validation.py","sensitivity_helpers.py","dataset_spec.json","README.md"):
            z.write(HERE/name,"scripts/"+name)
    with zipfile.ZipFile(partial) as z:assert z.testzip() is None
    os.replace(partial,target);print(f"MH_MAIN_RECORDS_READY: {target}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("prepare","check","smoke","main","status","collect"));p.add_argument("--project",type=Path,default=Path.cwd());a=p.parse_args();project=a.project.resolve()
    probe_root,_,registry,report=current_probe(project)
    if a.phase=="prepare":
        assert Path(sys.prefix).resolve()==project/".venv"
        import torch
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.obs_utils as ObsUtils
        assert torch.cuda.is_available();common.configure_precision(torch)
        prepare(project,torch,FileUtils,ObsUtils);return
    pointer=project/POINTER;assert pointer.exists(),"Run prepare first"
    root=Path(pointer.read_text(encoding="utf-8").strip()).resolve()
    assert Path(sys.prefix).resolve()==project/".venv"
    import torch
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.obs_utils as ObsUtils
    assert torch.cuda.is_available();common.configure_precision(torch);runtime=get_runtime(torch,ObsUtils)
    plan=check(root,project,registry,report,runtime)
    if a.phase=="check":return
    cache=load_cache(root/"mh_rendered_observations.hdf5",plan["demos"])
    if a.phase=="smoke":run_smoke(root,plan,registry,cache,torch,FileUtils,ObsUtils);return
    if a.phase=="status":
        rows=existing_trials(root,plan,registry,False)
        print(f'rollouts: {len(rows)}/4200; MSE pairs: {len(list((root/"mse").glob("*.json")))}/42; root={root}',flush=True);return
    if a.phase=="collect":collect(root,plan,registry);return
    assert a.phase=="main"
    run_main(root,plan,registry,cache,torch,FileUtils,ObsUtils)


if __name__=="__main__":main()
