"""Audit and summarize saved paired-evaluation records; no GPU execution."""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return max(0.0, center-radius), min(1.0, center+radius)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot-dependencies", required=True, type=Path)
    args = parser.parse_args()
    summary = json.loads((args.folder/"summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.folder/"run_manifest.json").read_text(encoding="utf-8"))
    with (args.folder/"episode_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert summary["status"] == manifest["status"] == "completed"
    labels = list(summary["models"])
    cases = sorted({r["case_id"] for r in rows}, key=lambda name:int(name[5:]))
    assert len(rows) == len(labels)*len(cases)
    assert len({(r["model"],r["case_id"]) for r in rows}) == len(rows)
    assert all(len({r["initial_policy_observation_sha256"] for r in rows if r["case_id"] == case}) == 1 for case in cases)
    assert all(float(r["state_restore_max_abs_error"]) == 0 for r in rows)
    outcomes = {label:{r["case_id"]:int(r["success"]) for r in rows if r["model"] == label} for label in labels}
    metrics = []
    for label in labels:
        these = [r for r in rows if r["model"] == label]
        successful = [r for r in these if int(r["success"])]
        k, n = len(successful), len(these)
        assert k == summary["models"][label]["successes"] and n == len(cases)
        lower, upper = wilson(k,n)
        metrics.append({"model":label,"role":summary["models"][label]["role"],
                        "epoch":summary["models"][label]["epoch"],"successes":k,"trials":n,
                        "success_rate":k/n,"wilson95_lower":lower,"wilson95_upper":upper,
                        "mean_steps_all_trials":statistics.mean(int(r["steps"]) for r in these),
                        "mean_success_steps":statistics.mean(int(r["steps"]) for r in successful) if successful else "",
                        "failures":n-k})
    pair_rows = []
    for i,left in enumerate(labels):
        for right in labels[i+1:]:
            a,b = outcomes[left],outcomes[right]
            both_success=sum(a[c] and b[c] for c in cases)
            left_only=sum(a[c] and not b[c] for c in cases)
            right_only=sum(not a[c] and b[c] for c in cases)
            both_failure=sum(not a[c] and not b[c] for c in cases)
            expected=summary["paired_success_counts"][f"{left}__vs__{right}"]
            assert [both_success,left_only,right_only,both_failure] == [expected[k] for k in ["both_success","left_only_success","right_only_success","both_failure"]]
            pair_rows.append({"left":left,"right":right,"both_success":both_success,"left_only_success":left_only,"right_only_success":right_only,"both_failure":both_failure,"right_minus_left_success_rate":(right_only-left_only)/len(cases)})
    args.output.mkdir(parents=True,exist_ok=True)
    for filename,data in [("model_metrics.csv",metrics),("paired_comparisons.csv",pair_rows),
                          ("case_outcomes.csv",[{"case_id":case,**{label:outcomes[label][case] for label in labels}} for case in cases])]:
        with (args.output/filename).open("w",newline="",encoding="utf-8-sig") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader();writer.writerows(data)
    sys.path.insert(0,str(args.plot_dependencies.resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    palette={"baseline50":"#64748b","fixed50":"#2563eb","random50":"#d97706","fixed40":"#2563eb","random40":"#d97706"}
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.5),constrained_layout=True)
    display={"baseline50":"No aug\n50","fixed50":"Fixed\n50","random50":"Random\n50","fixed40":"Fixed\n40*","random40":"Random\n40*"}
    for i,r in enumerate(metrics):
        y=r["success_rate"]
        bar=axes[0].bar(i,y,width=.65,color=palette[r["model"]],alpha=.85)
        if r["role"] == "diagnostic_only":
            bar[0].set_hatch("//");bar[0].set_alpha(.55)
        axes[0].errorbar(i,y,yerr=[[max(0,y-r["wilson95_lower"])],[max(0,r["wilson95_upper"]-y)]],fmt="none",ecolor="#334155",capsize=4)
        axes[0].text(i,y+.025,f"{r['successes']}/{r['trials']}",ha="center",fontsize=10)
    axes[0].axvline(2.5,color="#94a3b8",linestyle=":")
    axes[0].set(xticks=list(range(len(metrics))),xticklabels=[display[r["model"]] for r in metrics],ylim=(0,1.08),ylabel="Success rate",title="Shared clean cases (95% Wilson intervals)")
    for label,color in [("fixed","#2563eb"),("random","#d97706")]:
        values=[summary["models"][label+str(e)]["success_rate"] for e in (40,50)]
        axes[1].plot([40,50],values,"o-",color=color,label=label.capitalize())
        for x,y in zip([40,50],values):
            axes[1].annotate(f"{round(y*100)}%",(x,y),xytext=(5,5),textcoords="offset points")
    axes[1].set(xlim=(38,53),xticks=[40,50],ylim=(.5,1),xlabel="Checkpoint epoch",ylabel="Success rate",title="Diagnostic: same 50 cases at epochs 40 and 50")
    axes[1].legend()
    for axis in axes:
        axis.grid(axis="y",alpha=.2);axis.set_axisbelow(True)
        axis.spines[["top","right"]].set_visible(False)
    fig.suptitle("Paired Lift evaluation / training seed 1 / *40-epoch models are diagnostic only",fontsize=11)
    fig.savefig(args.output/"paired_success_comparison.png",dpi=180)
    fig.savefig(args.output/"paired_success_comparison.svg")
    plt.close(fig)
    print(json.dumps({"verified_rows":len(rows),"shared_cases":len(cases),"models":metrics},indent=2))


if __name__ == "__main__":
    main()
