"""Plot the matched stack benchmarks and the pre-friction bounds comparison."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import EngFormatter, FuncFormatter

from run_stacks import AB_COUNTS, BATCH, COUNTS, FRICTION, RESULTS, STEPS, batches, write_csv


LANDING = (1, 60)
LATE = (421, 600)
COLORS = ("#2457a6", "#b74b21")
WINDOW_COLORS = ("#e3eaf6", "#e6efe8")


def save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(RESULTS / f"{name}.{suffix}", dpi=200)
    plt.close(fig)


def mark_windows(ax):
    for bounds, color in zip((LANDING, LATE), WINDOW_COLORS):
        ax.axvspan(*bounds, color=color, zorder=0)
    ax.set_xlim(1, STEPS)
    ax.grid(axis="y", alpha=0.28)


def midpoint(row):
    return mean((int(row["first_step"]), int(row["last_step"])))


def plot_ab(rows):
    fig, axes = plt.subplots(2, 3, sharex=True, figsize=(12, 6.3))
    fig.subplots_adjust(left=0.074, right=0.983, top=0.86, bottom=0.11, wspace=0.25, hspace=0.18)
    columns = (("candidate_pairs", "Candidate pairs"), ("horizontal_median", "Median speed (m/s)"),
               ("horizontal_p95", "95th-percentile speed (m/s)"))
    for count, panels in zip(AB_COUNTS, axes):
        for (metric, title), ax in zip(columns, panels):
            mark_windows(ax)
            if count == AB_COUNTS[0]:
                ax.set_title(title)
            for mu, color in zip(FRICTION, COLORS):
                values = {}
                for row in rows:
                    if int(row["bodies"]) == count and float(row["mu"]) == mu:
                        values.setdefault(midpoint(row), []).append(float(row[metric]))
                steps = sorted(values)
                ax.plot(steps, [mean(values[step]) for step in steps], color=color,
                        marker="o", markersize=3, linewidth=1.7, label=f"μ = {mu:g}")
                if any(len(repeats) > 1 for repeats in values.values()):
                    ax.fill_between(steps, [min(values[step]) for step in steps],
                                    [max(values[step]) for step in steps], color=color, alpha=0.15)
            ax.set_ylim(bottom=0)
        panels[0].set_ylabel(f"{count:,} dynamic boxes", fontweight="bold")
        panels[0].yaxis.set_major_formatter(EngFormatter(sep=""))
    curves, labels = axes[0, 0].get_legend_handles_labels()
    window_labels = ("Initial landing (steps 1–60)", "Late run (steps 421–600)")
    patches = [Patch(facecolor=color) for color in WINDOW_COLORS]
    fig.legend([*curves, *patches], [*labels, *window_labels], loc="upper center",
               bbox_to_anchor=(0.5, 0.953), ncols=4, frameon=False)
    fig.suptitle("Stack motion and broad-phase candidate pairs", y=0.99)
    fig.supxlabel("Simulation step (60-step batch midpoint)")
    save(fig, "friction_ab")


def plot_scaling(rows):
    scaling = []
    metrics = ("physics_wall_ms", "prediction_and_broad_phase")
    for count in COUNTS:
        selected = [r for r in rows if int(r["bodies"]) == count and float(r["mu"]) == 0
                    and int(r["repeat"]) == 1 and int(r["first_step"]) >= LATE[0]]
        if len(selected) != (LATE[1] - LATE[0] + 1) // BATCH:
            continue
        scaling.append({"bodies": count, "first_step": LATE[0], "last_step": LATE[1],
                        **{key: mean(float(r[key]) for r in selected) for key in metrics}})
    write_csv(RESULTS / "scaling.csv", scaling)

    fig, ax = plt.subplots(figsize=(7.1, 4.2), layout="constrained")
    for metric, color, label in zip(metrics, COLORS, ("AVBD step wall time", "Prediction + broad phase")):
        ax.plot([r["bodies"] for r in scaling], [r[metric] for r in scaling], "o-", color=color, label=label)
    ax.set(title="Fixed-bounds body-count scaling (steps 421–600)", xlabel="Dynamic boxes", ylabel="Time (ms)")
    ax.set_xticks(COUNTS)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x / 1000)}k"))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.28)
    ax.legend(frameon=False)
    save(fig, "fixed_bounds_scaling")


def plot_bounds():
    fig, ax = plt.subplots(figsize=(7.1, 4.2), layout="constrained")
    rows = []
    for mode, color in zip(("fixed", "dynamic"), COLORS):
        log = RESULTS / f"bounds_60k_{mode}.log"
        source = list(batches(log))
        if len(source) != STEPS // BATCH:
            raise ValueError(f"Expected {STEPS // BATCH} complete reports in {log}")
        times = [float(row["prediction_and_broad_phase"]) for row in source]
        steps = [n * BATCH + (BATCH + 1) / 2 for n, _ in enumerate(times)]
        ax.plot(steps, times, "o-", color=color, label=f"{mode.capitalize()} Morton bounds")
        rows.extend({"bounds": mode, "first_step": n * BATCH + 1, "last_step": (n + 1) * BATCH,
                     "prediction_and_broad_phase_ms": time} for n, time in enumerate(times))
    write_csv(RESULTS / "bounds_60k.csv", rows)
    ax.set(title="Morton bounds comparison at 60,000 boxes", xlabel="Simulation step (60-step batch midpoint)",
           ylabel="Prediction + broad phase (ms)")
    ax.set_ylim(bottom=0)
    ax.set_xlim(1, STEPS)
    ax.grid(axis="y", alpha=0.28)
    ax.legend(frameon=False)
    save(fig, "fixed_vs_dynamic_60k")


def export_candidates():
    log = RESULTS / "candidates_60k_fixed.log"
    rows = list(batches(log))
    if len(rows) != STEPS // BATCH:
        raise ValueError(f"Expected {STEPS // BATCH} complete reports in {log}")
    metrics = ("candidate_pairs", "traversal", "prediction_and_broad_phase", "physics_wall_ms")
    write_csv(RESULTS / "candidates_60k_fixed.csv", [
        {"first_step": i * BATCH + 1, "last_step": (i + 1) * BATCH, **{key: row[key] for key in metrics}}
        for i, row in enumerate(rows)
    ])


def main():
    plot_bounds()
    with (RESULTS / "stacks_runs.csv").open(newline="", encoding="utf-8") as stream:
        complete = {(r["bodies"], float(r["mu"]), r["repeat"]) for r in csv.DictReader(stream) if r["ok"] == "True"}
    with (RESULTS / "stacks_batches.csv").open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if (r["bodies"], float(r["mu"]), r["repeat"]) in complete]
    plot_ab(rows)
    plot_scaling(rows)
    export_candidates()


if __name__ == "__main__":
    main()
