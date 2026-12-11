"""Compare existing logs; no server access or model execution."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path


def parse(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    decoder = json.JSONDecoder()
    config, _ = decoder.raw_decode(text.split("============= New Training Run with Config =============", 1)[1].lstrip())
    result = {"config": config, "train": {}, "validation": {}, "rollouts": {}}
    for m in re.finditer(r"(?m)^(Train|Validation) Epoch (\d+)\s*\n", text):
        result[m[1].lower()][int(m[2])] = decoder.raw_decode(text[m.end():].lstrip())[0]
    for m in re.finditer(r"(?m)^Epoch (\d+) Rollouts took[^\n]*\nEnv: ([^\n]+)\n", text):
        result["rollouts"][int(m[1])] = decoder.raw_decode(text[m.end():].lstrip())[0]
    result["checkpoint_paths"] = re.findall(r"(?m)^save checkpoint to (.+/models/model_epoch_\d+\.pth)\s*$", text)
    result["traceback_present"] = "Traceback (most recent call last)" in text
    result["finished_successfully"] = "finished run successfully!" in text
    return result


def normalized_config(config):
    config = json.loads(json.dumps(config))
    config["experiment"].pop("name")
    config["train"].pop("data")
    config["train"].pop("output_dir")
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot-dependencies", required=True, type=Path)
    args = parser.parse_args()
    inputs = {
        "No augmentation": Path(r"/local/user\Downloads\baseline_20261102_165306.log"),
        "Fixed brightness": Path(r"/local/user\Downloads\brightness_fixed_20261102_194131.log"),
        "Random transition": Path(r"/local/user\Downloads\brightness_random_20261102_194131.log"),
    }
    data = {label: parse(path) for label, path in inputs.items()}
    original = normalized_config(data["No augmentation"]["config"])
    assert all(normalized_config(item["config"]) == original for item in data.values())
    assert all(item["finished_successfully"] and not item["traceback_present"] for item in data.values())
    args.output.mkdir(parents=True, exist_ok=True)
    combined = []
    for epoch in sorted(data["No augmentation"]["train"]):
        for label, item in data.items():
            combined.append({"condition": label, "epoch": epoch,
                "train_loss": item["train"][epoch]["Loss"],
                "validation_loss": item["validation"][epoch]["Loss"],
                "development_success_rate": item["rollouts"].get(epoch, {}).get("Success_Rate", ""),
                "development_trials": 10 if epoch in item["rollouts"] else ""})
    with (args.output / "comparison_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    summary = {
        "configuration_check": "Identical after removing experiment name, training dataset and output directory",
        "limits": ["One training seed", "Ten development rollouts per checkpoint",
                   "Initial states not established as paired across conditions",
                   "Training augmentation has been applied; rollout brightness robustness not yet evaluated",
                   "Generator audit manifest was not found in local Downloads during this analysis"],
        "conditions": {},
    }
    for label, item in data.items():
        summary["conditions"][label] = {
            "source_log": str(inputs[label]),
            "training_dataset": item["config"]["train"]["data"][0]["path"],
            "training_seed": item["config"]["train"]["seed"],
            "train_loss_epoch_50": item["train"][50]["Loss"],
            "validation_loss_epoch_50": item["validation"][50]["Loss"],
            "train_loss_epoch_40": item["train"][40]["Loss"],
            "validation_loss_epoch_40": item["validation"][40]["Loss"],
            "development_success_rates": {str(e): r["Success_Rate"] for e, r in item["rollouts"].items()},
            "checkpoint_paths": item["checkpoint_paths"],
        }
    (args.output / "comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.path.insert(0, str(args.plot_dependencies.resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#64748b", "#2563eb", "#d97706"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4), constrained_layout=True)
    for (label, item), color in zip(data.items(), colors):
        epochs = sorted(item["train"])
        axes[0].plot(epochs, [item["train"][e]["Loss"] for e in epochs], label=label, color=color)
        axes[1].plot(epochs, [item["validation"][e]["Loss"] for e in epochs], color=color, alpha=0.8)
        rollout_epochs = sorted(item["rollouts"])
        axes[2].plot(rollout_epochs, [item["rollouts"][e]["Success_Rate"] for e in rollout_epochs], "o-", color=color)
    axes[0].set(title="Training loss", xlabel="Epoch (100 updates)", ylabel="Action prediction loss")
    axes[1].set(title="Clean validation loss (10 batches/epoch)", xlabel="Epoch")
    axes[2].set(title="Clean development success (10 trials)", xlabel="Epoch", ylabel="Success rate", ylim=(0, 1.08), xticks=[10,20,30,40,50])
    axes[0].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Lift PH / BC-RNN / training seed 1 — exploratory comparison", fontsize=12)
    fig.savefig(args.output / "comparison_learning_curves.png", dpi=180)
    fig.savefig(args.output / "comparison_learning_curves.svg")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
