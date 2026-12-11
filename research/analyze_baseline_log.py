"""Parse actual robomimic logs without rerunning training or evaluation."""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path


def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot-dependencies", type=Path)
    parser.add_argument("--condition", default="no augmentation")
    args = parser.parse_args()
    raw = args.log.read_text(encoding="utf-8", errors="replace")
    decoder = json.JSONDecoder()
    marker = "============= New Training Run with Config ============="
    config, _ = decoder.raw_decode(raw.split(marker, 1)[1].lstrip())
    records = {"Train": {}, "Validation": {}}
    for match in re.finditer(r"(?m)^(Train|Validation) Epoch (\d+)\s*\n", raw):
        record, _ = decoder.raw_decode(raw[match.end():].lstrip())
        records[match[1]][int(match[2])] = record
    rollouts = {}
    for match in re.finditer(r"(?m)^Epoch (\d+) Rollouts took[^\n]*\nEnv: ([^\n]+)\n", raw):
        record, _ = decoder.raw_decode(raw[match.end():].lstrip())
        record["environment"] = match[2]
        rollouts[int(match[1])] = record
    assert records["Train"] and records["Validation"] and rollouts
    assert all(math.isfinite(r["Loss"]) for group in records.values() for r in group.values())
    assert "finished run successfully!" in raw
    epochs = sorted(records["Train"])
    n = config["experiment"]["rollout"]["n"]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "epoch_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "validation_loss", "development_success_rate", "rollouts_n"])
        writer.writeheader()
        for epoch in epochs:
            writer.writerow({"epoch": epoch, "train_loss": records["Train"][epoch]["Loss"],
                             "validation_loss": records["Validation"][epoch]["Loss"],
                             "development_success_rate": rollouts.get(epoch, {}).get("Success_Rate", ""),
                             "rollouts_n": n if epoch in rollouts else ""})
    final_epoch = max(rollouts)
    final_successes = round(rollouts[final_epoch]["Success_Rate"] * n)
    summary = {
        "source_log": str(args.log.resolve()),
        "experiment": config["experiment"]["name"],
        "training_condition": args.condition,
        "training_dataset": config["train"]["data"][0]["path"],
        "training_seed": config["train"]["seed"],
        "training_epochs": len(epochs),
        "training_updates": len(epochs) * config["experiment"]["epoch_every_n_steps"],
        "first_train_loss": records["Train"][epochs[0]]["Loss"],
        "last_train_loss": records["Train"][epochs[-1]]["Loss"],
        "first_validation_loss": records["Validation"][epochs[0]]["Loss"],
        "last_validation_loss": records["Validation"][epochs[-1]]["Loss"],
        "minimum_validation_loss_epoch": min(records["Validation"], key=lambda e: records["Validation"][e]["Loss"]),
        "sum_training_epoch_minutes": sum(r["Time_Epoch"] for r in records["Train"].values()),
        "sum_validation_epoch_minutes": sum(r["Time_Epoch"] for r in records["Validation"].values()),
        "sum_development_rollout_minutes": sum(r["Time_Episode"] for r in rollouts.values()),
        "final_development_successes": final_successes,
        "final_development_trials": n,
        "final_development_wilson95": wilson(final_successes, n),
        "traceback_present": "Traceback (most recent call last)" in raw,
        "rollouts": rollouts,
        "limits": ["One training seed", "Ten development trials per checkpoint",
                   "Rollout summaries do not establish brightness robustness; see training_condition for training augmentation",
                   "Timing sums exclude initialization, model serialization and other overhead",
                   "Wilson interval describes trial uncertainty only, not training-seed variation"],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.plot_dependencies:
        sys.path.insert(0, str(args.plot_dependencies.resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    axes[0].plot(epochs, [records["Train"][e]["Loss"] for e in epochs], label="Training", color="#2563eb")
    axes[0].plot(epochs, [records["Validation"][e]["Loss"] for e in epochs], label="Validation (10 batches/epoch)", color="#d97706", alpha=0.85)
    axes[0].set(xlabel="Epoch (100 updates)", ylabel="Action prediction loss", title="Prediction loss")
    axes[0].legend(fontsize=8)
    rollout_epochs = sorted(rollouts)
    rates = [rollouts[e]["Success_Rate"] for e in rollout_epochs]
    intervals = [wilson(round(rate * n), n) for rate in rates]
    axes[1].errorbar(rollout_epochs, rates,
        yerr=[[max(0.0, p-ci[0]) for p, ci in zip(rates, intervals)], [max(0.0, ci[1]-p) for p, ci in zip(rates, intervals)]],
        fmt="o-", capsize=4, color="#15803d")
    for epoch, rate in zip(rollout_epochs, rates):
        axes[1].annotate(f"{round(rate*n)}/{n}", (epoch, rate), xytext=(7, 5), textcoords="offset points", fontsize=9)
    axes[1].set(xlabel="Epoch", ylabel="Task success rate", ylim=(0, 1.08), xticks=rollout_epochs,
                title="Development rollouts (95% Wilson intervals)")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Lift PH / RGB BC-RNN / {args.condition} / training seed {config['train']['seed']}", fontsize=12)
    fig.savefig(args.output / "baseline_learning_curves.png", dpi=180)
    fig.savefig(args.output / "baseline_learning_curves.svg")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
