"""Audit the frozen MH result archive and compute matched RQ1/RQ2 contrasts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import statistics
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
PACKAGE = HERE / "mh_external_20261125"
FACTORS = ("native", "dark_input")
FACTOR_VALUES = {"native": 1.0, "dark_input": 0.8}
CONDITIONS = ("noaug", "shuffled", "brightening", "darkening", "mixed", "sigma002", "sigma010")
SEEDS = (1, 2, 3)
CONTRASTS = [
    ("baseline", "shuffled", "noaug"),
    ("RQ1", "shuffled", "brightening"),
    ("RQ1", "shuffled", "darkening"),
    ("RQ1 supplementary", "mixed", "brightening"),
    ("RQ1 supplementary", "mixed", "darkening"),
    ("RQ1 supplementary", "shuffled", "mixed"),
    ("RQ2", "shuffled", "sigma002"),
    ("RQ2", "sigma010", "shuffled"),
]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def mean_sd(values):
    return {"mean": statistics.mean(values), "seed_sample_sd": statistics.stdev(values)}


def paired(left, right):
    assert left.keys() == right.keys()
    wins = sum(left[name] > right[name] for name in left)
    losses = sum(left[name] < right[name] for name in left)
    return {"left_only_success": wins, "right_only_success": losses,
            "same_outcome": len(left) - wins - losses, "success_rate_delta": (wins - losses) / len(left)}


def audit(archive: Path):
    with ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        assert len(names) == len(bundle.namelist()) and bundle.testzip() is None
        plan_name, = [n for n in names if n.count("/") == 1 and n.endswith("/plan.json")]
        prefix = plan_name.removesuffix("plan.json")

        def read(name):
            return json.loads(bundle.read(prefix + name))

        plan = read("plan.json")
        plan_hash = sha(bundle.read(plan_name))
        summary = read("summary.json")
        gate = read("smoke_completed.json")
        assert summary["status"] == gate["status"] == "completed"
        assert summary["plan_sha256"] == gate["plan_sha256"] == plan_hash
        assert gate["runtime"] == plan["runtime"]
        assert len(gate["mse_smoke"]["checks"]) == 42
        assert len(gate["rollout_smoke"]["rollouts"]) == 12
        assert sha(bundle.read(prefix + "registry.json")) == plan["registry_sha256"]
        for script, field in (
            ("evaluate_mh_main.py", "evaluator_sha256"),
            ("shared_validation.py", "helper_sha256"),
            ("prepare_and_probe_mh.py", "probe_package_sha256"),
        ):
            assert sha(bundle.read(f"scripts/{script}")) == plan[field]
        assert sha((PACKAGE / "source/lift_mh_raw_v15.hdf5").read_bytes()) == plan["source_sha256"]
        demos = plan["demos"]
        assert len(demos) == len(set(demos)) == 100
        assert sum(plan["demo_lengths"][name] for name in demos) == 7228
        models = {m["model_id"]: m for m in read("registry.json")["models"]}
        assert len(models) == 21 and {(m["condition"], m["seed"]) for m in models.values()} == {
            (c, s) for c in CONDITIONS for s in SEEDS
        }
        assert {t["trial_id"] for t in plan["trial_plan"]} == {
            f"{model}__{demo}__{factor}" for model in models for demo in demos for factor in FACTORS
        }
        expected = {prefix + f"trials/{t['trial_id']}.json" for t in plan["trial_plan"]}
        assert len(plan["trial_plan"]) == len(expected) == 4200
        assert expected == {n for n in names if n.startswith(prefix + "trials/") and n.endswith(".json")}
        technical_errors = sorted(n for n in names if n.startswith(prefix + "errors/") and n.endswith(".json"))
        outcomes = defaultdict(dict)
        for t in plan["trial_plan"]:
            row = read(f"trials/{t['trial_id']}.json")
            model = models[t["model_id"]]
            assert all(row[k] == v for k, v in t.items())
            assert row["status"] == "completed" and row["plan_sha256"] == plan_hash
            assert row["checkpoint_sha256"] == model["checkpoint_sha256"]
            assert t["condition"] == model["condition"] and t["seed"] == model["seed"]
            assert row["factor"] == FACTOR_VALUES[t["factor_name"]]
            assert type(row["success"]) is int and row["success"] in (0, 1)
            assert 1 <= row["steps"] <= 400 and (row["success"] or row["steps"] == 400)
            assert row["termination"] == ("success" if row["success"] else "horizon")
            assert row["state_restore_max_abs_error"] <= 1e-10 and row["initial_robot_max_abs_error"] <= 1e-10
            assert row["initial_rgb_max_channel_difference"] <= 1 and row["initial_rgb_changed_pixel_fraction"] <= .001
            outcomes[t["condition"], t["seed"], t["factor_name"]][t["demo"]] = row["success"]

        demo_ids = np.concatenate([np.repeat(n, plan["demo_lengths"][n]) for n in demos])
        indices = np.concatenate([np.arange(plan["demo_lengths"][n]) for n in demos])
        mse = {}
        targets = None
        for model_id, model in models.items():
            for factor in FACTORS:
                stem = f"{model_id}__{factor}"
                row = read(f"mse/{stem}.json")
                assert row["status"] == "completed" and row["plan_sha256"] == plan_hash
                assert row["checkpoint_sha256"] == model["checkpoint_sha256"]
                assert (row["condition"], row["seed"], row["factor_name"]) == (model["condition"], model["seed"], factor)
                assert row["factor"] == FACTOR_VALUES[factor] and row["scalar_errors"] == 7228 * 7
                raw = bundle.read(prefix + f"mse_predictions/{stem}.npz")
                assert sha(raw) == row["prediction_sha256"]
                with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                    assert np.array_equal(data["demo_ids"], demo_ids) and np.array_equal(data["frame_indices"], indices)
                    assert data["predictions"].shape == data["targets"].shape == (7228, 7)
                    if targets is None:
                        targets = data["targets"]
                    else:
                        assert np.array_equal(targets, data["targets"])
                    component_mse = ((data["predictions"].astype(float) - targets.astype(float)) ** 2).mean(axis=0)
                assert np.isfinite(component_mse).all() and np.isclose(component_mse.mean(), row["mse"], rtol=1e-12)
                assert np.allclose(component_mse * 7228, row["squared_error_by_action"], rtol=1e-12, atol=1e-9)
                mse[model["condition"], model["seed"], factor] = {
                    "mse": row["mse"], "first_six_action_mse": float(component_mse[:6].mean()),
                    "gripper_mse": float(component_mse[6]),
                }

        assert len(summary["mse"]) == 42
        for row in summary["mse"]:
            assert mse[row["condition"], row["seed"], row["factor_name"]]["mse"] == row["mse"]
        assert len(summary["model_success_rates"]) == 42
        for row in summary["model_success_rates"]:
            values = outcomes[row["condition"], row["seed"], row["factor_name"]]
            assert len(values) == row["trials"] == 100 and sum(values.values()) == row["successes"]

    grouped = {}
    for condition in CONDITIONS:
        grouped[condition] = {}
        for factor in FACTORS:
            per_seed = []
            for seed in SEEDS:
                successes = sum(outcomes[condition, seed, factor].values())
                per_seed.append({"seed": seed, "successes": successes, "trials": 100, "success_rate": successes / 100,
                                 **mse[condition, seed, factor]})
            grouped[condition][factor] = {
                "per_seed": per_seed,
                **{metric: mean_sd([row[metric] for row in per_seed])
                   for metric in ("success_rate", "mse", "first_six_action_mse", "gripper_mse")},
            }
        grouped[condition]["dark_minus_native"] = [
            {"seed": seed, **paired(outcomes[condition, seed, "dark_input"], outcomes[condition, seed, "native"])}
            for seed in SEEDS
        ]

    for row in summary["condition_success_rates"]:
        derived = grouped[row["condition"]][row["factor_name"]]["success_rate"]
        assert abs(row["mean_success_rate"] - derived["mean"]) < 1e-12
        assert abs(row["seed_sample_sd"] - derived["seed_sample_sd"]) < 1e-12

    contrasts = []
    for question, left, right in CONTRASTS:
        for factor in FACTORS:
            per_seed = [
                {"seed": seed, **paired(outcomes[left, seed, factor], outcomes[right, seed, factor]),
                 "mse_delta": mse[left, seed, factor]["mse"] - mse[right, seed, factor]["mse"]}
                for seed in SEEDS
            ]
            contrasts.append({"question": question, "left_condition": left, "right_condition": right,
                              "factor": factor, "per_seed": per_seed,
                              "mean_success_rate_delta": statistics.mean(r["success_rate_delta"] for r in per_seed),
                              "mean_mse_delta": statistics.mean(r["mse_delta"] for r in per_seed)})
    return {"archive": str(archive), "plan_sha256": plan_hash, "source_sha256": plan["source_sha256"],
            "mse_pairs": len(mse), "main_rollouts": len(expected), "technical_error_records": technical_errors,
            "cache_repair": plan.get("cache_repair"), "conditions": grouped, "matched_contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.archive.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, condition in result["conditions"].items():
        print(name, *(f'{key}: success={100 * condition[key]["success_rate"]["mean"]:.2f}% '
                      f'MSE={condition[key]["mse"]["mean"]:.6f}' for key in FACTORS))


if __name__ == "__main__":
    main()
