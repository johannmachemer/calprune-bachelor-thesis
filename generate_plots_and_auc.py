"""Generate final plots: plots with mean ± std shading (3 runs: _a, _b, _c)
and AUC tables with mean ± std. All plots in PDF format.

Two plot sets:
  1. "loss_comparison" — Random, Magnitude, MaxScore CE, MaxScore MSE, MaxScore SB-ECE
  2. "score_comparison" — Random, Magnitude, MaxScore SB-ECE, MinScore SB-ECE, MinAbsScore SB-ECE

Folder structure:
  final_results_v2/
    T_1e-05/
      loss_comparison/
        plots/  (pdf)
        tables/ (csv)
      score_comparison/
        plots/  (pdf)
        tables/ (csv)

Usage:
    python generate_final_results_v2.py
"""

import json
import glob
import os
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Configuration ──────────────────────────────────────────────────────────────

EXPERIMENTS = [
    "CUB200_ResNet18",
    "CUB200_VGG16",
    "CIFAR10_ResNet18",
    "CIFAR10_VGG16",
    "CIFAR100_ResNet18",
    "CIFAR100_VGG16",
]

SUFFIXES = ["_a", "_b", "_c"]

TEMPERATURES = {
    "T_1e-05": {"value": 1e-05, "str": "1e-05"},
}

OUTPUT_DIR = "final_results_v2"
FIG_EXT = ".pdf"

# ── Method styles for the two plot sets ───────────────────────────────────────

LOSS_COMPARISON_STYLE = {
    "Random":          {"color": "#7f7f7f", "ls": ":",  "marker": "x"},
    "Magnitude":       {"color": "#d62728", "ls": "-.", "marker": "s"},
    "MaxScore CE":     {"color": "#1f77b4", "ls": "-",  "marker": "o"},
    "MaxScore MSE":    {"color": "#ff7f0e", "ls": "-",  "marker": "^"},
    "MaxScore SB-ECE": {"color": "#2ca02c", "ls": "-",  "marker": "D"},
}

SCORE_COMPARISON_STYLE = {
    "Random":             {"color": "#7f7f7f", "ls": ":",  "marker": "x"},
    "Magnitude":          {"color": "#d62728", "ls": "-.", "marker": "s"},
    "MaxScore SB-ECE":    {"color": "#2ca02c", "ls": "-",  "marker": "D"},
    "MinScore SB-ECE":    {"color": "#9467bd", "ls": "--", "marker": "v"},
    "MinAbsScore SB-ECE": {"color": "#8c564b", "ls": "--", "marker": "P"},
}

SBECE_ONLY_STYLE = {
    "MaxScore SB-ECE":    {"color": "#2ca02c", "ls": "-",  "marker": "D"},
    "MinScore SB-ECE":    {"color": "#9467bd", "ls": "--", "marker": "v"},
    "MinAbsScore SB-ECE": {"color": "#8c564b", "ls": "--", "marker": "P"},
}

# Aggregation groups
BY_DATASET = {
    "CIFAR-10":  ["CIFAR10_ResNet18", "CIFAR10_VGG16"],
    "CIFAR-100": ["CIFAR100_ResNet18", "CIFAR100_VGG16"],
    "CUB-200":   ["CUB200_ResNet18", "CUB200_VGG16"],
}

BY_MODEL = {
    "ResNet-18": ["CUB200_ResNet18", "CIFAR10_ResNet18", "CIFAR100_ResNet18"],
    "VGG-16":    ["CUB200_VGG16", "CIFAR10_VGG16", "CIFAR100_VGG16"],
}


# ── Data loading helpers ──────────────────────────────────────────────────────

def _load_latest_json(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    with open(files[-1]) as f:
        return json.load(f)


def _extract_series(iterations_dict):
    iterations = sorted(iterations_dict.items(), key=lambda x: int(x[0]))
    fprs = [v["results"]["FilterPruningRatio"] for _, v in iterations]
    accs = [v["results"]["Accuracy"] for _, v in iterations]
    eces = [v["results"]["ECE"] for _, v in iterations]
    return {"fpr": np.array(fprs), "acc": np.array(accs), "ece": np.array(eces)}


def load_eval_results(exp_name_with_suffix):
    pattern = f"results/{exp_name_with_suffix}/{exp_name_with_suffix}_evaluation_results_*.json"
    return _load_latest_json(pattern)


def _find_temp_search_with_method(exp_name_with_suffix, temp_str, method_prefix,
                                   expected_iters=21):
    pattern = f"results/{exp_name_with_suffix}/{exp_name_with_suffix}_temp_search_SB_T{temp_str}_*.json"
    files = sorted(glob.glob(pattern))
    for fp in reversed(files):
        with open(fp) as f:
            data = json.load(f)
        for k, v in data.get("methods", {}).items():
            if k.startswith(method_prefix) and len(v) == expected_iters:
                return data
    return None


def get_single_run_series(exp_name, suffix, temp_str):
    full = f"{exp_name}{suffix}"
    series = {}
    eval_data = load_eval_results(full)

    if eval_data is None:
        print(f"  WARNING: no evaluation_results for {full}")
        return series

    if "random_prune_results" in eval_data:
        series["Random"] = _extract_series(eval_data["random_prune_results"]["results"])
    if "magnitude_prune_results" in eval_data:
        series["Magnitude"] = _extract_series(eval_data["magnitude_prune_results"]["results"])
    if "max_score_results" in eval_data and "CE" in eval_data["max_score_results"]:
        series["MaxScore CE"] = _extract_series(eval_data["max_score_results"]["CE"])
    if "max_score_results" in eval_data and "MSE" in eval_data["max_score_results"]:
        series["MaxScore MSE"] = _extract_series(eval_data["max_score_results"]["MSE"])

    for prefix, label in [("max_score_SB", "MaxScore SB-ECE"),
                           ("min_score_SB", "MinScore SB-ECE"),
                           ("min_abs_score_SB", "MinAbsScore SB-ECE")]:
        ts = _find_temp_search_with_method(full, temp_str, prefix)
        if ts is not None:
            key = f"{prefix}_T{temp_str}"
            if key in ts.get("methods", {}):
                series[label] = _extract_series(ts["methods"][key])

    return series


def get_aggregated_series(exp_name, temp_str):
    runs = []
    for suffix in SUFFIXES:
        s = get_single_run_series(exp_name, suffix, temp_str)
        runs.append(s)

    all_methods = set()
    for r in runs:
        all_methods.update(r.keys())

    aggregated = {}
    for method in all_methods:
        run_data = [r[method] for r in runs if method in r]
        if not run_data:
            continue
        n = len(run_data)
        fpr = run_data[0]["fpr"]
        acc_stack = np.array([r["acc"] for r in run_data])
        ece_stack = np.array([r["ece"] for r in run_data])

        aggregated[method] = {
            "fpr": fpr,
            "acc_mean": acc_stack.mean(axis=0),
            "acc_std": acc_stack.std(axis=0) if n > 1 else np.zeros_like(fpr),
            "ece_mean": ece_stack.mean(axis=0),
            "ece_std": ece_stack.std(axis=0) if n > 1 else np.zeros_like(fpr),
            "n_runs": n,
        }
    return aggregated


# ── AUC computation ───────────────────────────────────────────────────────────

def compute_auc(xs, ys):
    return float(np.trapezoid(ys, xs))


# ── Generic plotting ─────────────────────────────────────────────────────────

def plot_experiment(exp_name, agg_series, metric, ax, method_style):
    y_mean = "acc_mean" if metric == "Accuracy" else "ece_mean"
    y_std = "acc_std" if metric == "Accuracy" else "ece_std"

    for method_label, style in method_style.items():
        if method_label not in agg_series:
            continue
        s = agg_series[method_label]
        fpr = s["fpr"]
        mean = s[y_mean]
        std = s[y_std]

        ax.plot(fpr, mean,
                color=style["color"], linestyle=style["ls"],
                marker=style["marker"], markersize=3, linewidth=1.4,
                label=method_label)
        if s["n_runs"] > 1:
            ax.fill_between(fpr, mean - std, mean + std,
                            color=style["color"], alpha=0.15, linewidth=0)

    ax.set_xlabel("Pruning Ratio (%)")
    ax.set_ylabel(metric)
    ax.set_title(exp_name.replace("_", " "))
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)


def generate_plots(temp_str, all_data, out_dir, method_style):
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    for metric in ["Accuracy", "ECE"]:
        # Combined 2x3
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        fig.suptitle(
            f"{metric} vs Pruning Ratio — T={temp_str}  (mean ± std, n=3)",
            fontsize=12,
        )
        for idx, exp_name in enumerate(EXPERIMENTS):
            ax = axes[idx // 3][idx % 3]
            plot_experiment(exp_name, all_data[exp_name], metric, ax, method_style)

        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center",
                   ncol=len(method_style), fontsize=8, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=[0, 0.05, 1, 0.96])
        path = os.path.join(plots_dir, f"all_experiments_{metric.lower()}{FIG_EXT}")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")

        # Individual
        for exp_name in EXPERIMENTS:
            fig_s, ax_s = plt.subplots(figsize=(5, 3.5))
            plot_experiment(exp_name, all_data[exp_name], metric, ax_s, method_style)
            ax_s.legend(fontsize=7, loc="best")
            fig_s.tight_layout()
            path = os.path.join(plots_dir, f"{exp_name}_{metric.lower()}{FIG_EXT}")
            fig_s.savefig(path, bbox_inches="tight")
            plt.close(fig_s)
            print(f"  Saved: {path}")


def generate_auc_plots(temp_str, all_data, out_dir, method_style):
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    method_labels = list(method_style.keys())
    n_methods = len(method_labels)
    x = np.arange(len(EXPERIMENTS))
    bar_width = 0.8 / n_methods

    for metric, y_mean_key, y_std_key, higher_better in [
        ("Accuracy", "acc_mean", "acc_std", True),
        ("ECE", "ece_mean", "ece_std", False),
    ]:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for mi, method in enumerate(method_labels):
            style = method_style[method]
            auc_means, auc_stds = [], []
            for exp_name in EXPERIMENTS:
                if method in all_data[exp_name]:
                    s = all_data[exp_name][method]
                    auc_means.append(compute_auc(s["fpr"], s[y_mean_key]))
                    auc_plus = compute_auc(s["fpr"], s[y_mean_key] + s[y_std_key])
                    auc_minus = compute_auc(s["fpr"], s[y_mean_key] - s[y_std_key])
                    auc_stds.append((auc_plus - auc_minus) / 2)
                else:
                    auc_means.append(0)
                    auc_stds.append(0)

            offset = (mi - n_methods / 2 + 0.5) * bar_width
            ax.bar(x + offset, auc_means, bar_width * 0.9,
                   yerr=auc_stds, capsize=2,
                   color=style["color"], label=method)

        ax.set_xticks(x)
        ax.set_xticklabels([e.replace("_", " ") for e in EXPERIMENTS],
                           rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(f"AUC ({metric})")
        direction = "higher is better" if higher_better else "lower is better"
        ax.set_title(f"AUC of {metric} — T={temp_str}  ({direction}, mean ± std)", fontsize=11)
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
        fig.tight_layout()
        path = os.path.join(plots_dir, f"auc_{metric.lower()}_bar{FIG_EXT}")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")


def generate_tables(all_data_per_run, out_dir, method_style):
    tables_dir = os.path.join(out_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    method_labels = list(method_style.keys())

    for metric, y_key in [("accuracy", "acc"), ("ece", "ece")]:
        csv_path = os.path.join(tables_dir, f"auc_{metric}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["Experiment"]
            for method in method_labels:
                header.extend([f"{method} (mean)", f"{method} (std)"])
            writer.writerow(header)

            for exp_name in EXPERIMENTS:
                row = [exp_name]
                for method in method_labels:
                    aucs = []
                    for suffix in SUFFIXES:
                        run_key = f"{exp_name}{suffix}"
                        if run_key in all_data_per_run and method in all_data_per_run[run_key]:
                            s = all_data_per_run[run_key][method]
                            aucs.append(compute_auc(s["fpr"], s[y_key]))
                    if aucs:
                        row.append(f"{np.mean(aucs):.4f}")
                        row.append(f"{np.std(aucs):.4f}")
                    else:
                        row.extend(["", ""])
                writer.writerow(row)
        print(f"  Saved: {csv_path}")


def generate_aggregated_plots(all_data, out_dir, temp_str, method_style):
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    groups = {}
    for name, exps in BY_DATASET.items():
        groups[f"dataset_{name}"] = (name, exps)
    for name, exps in BY_MODEL.items():
        groups[f"model_{name}"] = (name, exps)

    for group_key, (group_label, exp_list) in groups.items():
        n_exps = len(exp_list)
        for metric in ["Accuracy", "ECE"]:
            fig, axes = plt.subplots(1, n_exps, figsize=(5 * n_exps, 3.5), squeeze=False)
            fig.suptitle(f"{group_label} — {metric} vs Pruning Ratio (T={temp_str}, mean ± std, n=3)",
                         fontsize=11)
            for ei, exp_name in enumerate(exp_list):
                ax = axes[0][ei]
                if exp_name in all_data:
                    plot_experiment(exp_name, all_data[exp_name], metric, ax, method_style)
                ax.legend(fontsize=6, loc="best")
            fig.tight_layout(rect=[0, 0, 1, 0.92])
            path = os.path.join(plots_dir, f"{group_key}_{metric.lower()}{FIG_EXT}")
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    for temp_label, temp_cfg in TEMPERATURES.items():
        temp_str = temp_cfg["str"]
        print(f"\n{'='*60}")
        print(f"Generating results for {temp_label} (T={temp_str})")
        print(f"{'='*60}")

        # Load data
        all_data = {}
        all_data_per_run = {}
        for exp_name in EXPERIMENTS:
            print(f"  Loading {exp_name}...")
            all_data[exp_name] = get_aggregated_series(exp_name, temp_str)
            loaded = list(all_data[exp_name].keys())
            n_runs = {m: all_data[exp_name][m]["n_runs"] for m in loaded}
            print(f"    Methods: {n_runs}")

            for suffix in SUFFIXES:
                run_key = f"{exp_name}{suffix}"
                all_data_per_run[run_key] = get_single_run_series(exp_name, suffix, temp_str)

        # ── Loss comparison (Random, Magnitude, MaxScore CE/MSE/SB-ECE) ──
        out_loss = os.path.join(OUTPUT_DIR, temp_label, "loss_comparison")
        print("\n  === Loss Comparison ===")
        print("  Generating plots...")
        generate_plots(temp_str, all_data, out_loss, LOSS_COMPARISON_STYLE)
        print("  Generating AUC bar charts...")
        generate_auc_plots(temp_str, all_data, out_loss, LOSS_COMPARISON_STYLE)
        print("  Generating AUC tables...")
        generate_tables(all_data_per_run, out_loss, LOSS_COMPARISON_STYLE)
        print("  Generating aggregated plots...")
        generate_aggregated_plots(all_data, out_loss, temp_str, LOSS_COMPARISON_STYLE)

        # ── Score comparison (Random, Magnitude, MaxScore/MinScore/MinAbsScore SB-ECE) ──
        out_score = os.path.join(OUTPUT_DIR, temp_label, "score_comparison")
        print("\n  === Score Comparison ===")
        print("  Generating plots...")
        generate_plots(temp_str, all_data, out_score, SCORE_COMPARISON_STYLE)
        print("  Generating AUC bar charts...")
        generate_auc_plots(temp_str, all_data, out_score, SCORE_COMPARISON_STYLE)
        print("  Generating AUC tables...")
        generate_tables(all_data_per_run, out_score, SCORE_COMPARISON_STYLE)
        print("  Generating aggregated plots...")
        generate_aggregated_plots(all_data, out_score, temp_str, SCORE_COMPARISON_STYLE)

        # ── SB-ECE only (MaxScore/MinScore/MinAbsScore SB-ECE, no baselines) ──
        out_sbece = os.path.join(OUTPUT_DIR, temp_label, "sbece_only")
        print("\n  === SB-ECE Only ===")
        print("  Generating plots...")
        generate_plots(temp_str, all_data, out_sbece, SBECE_ONLY_STYLE)
        print("  Generating AUC bar charts...")
        generate_auc_plots(temp_str, all_data, out_sbece, SBECE_ONLY_STYLE)
        print("  Generating AUC tables...")
        generate_tables(all_data_per_run, out_sbece, SBECE_ONLY_STYLE)
        print("  Generating aggregated plots...")
        generate_aggregated_plots(all_data, out_sbece, temp_str, SBECE_ONLY_STYLE)

    print(f"\nDone! Results in ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
