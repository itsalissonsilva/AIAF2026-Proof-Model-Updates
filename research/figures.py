"""Render the historical and geometry figures from committed numeric results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def save(figure, destination):
    figure.savefig(destination.with_suffix(".png"), dpi=220, bbox_inches="tight", facecolor="white")
    figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def historical_figure(data, output):
    methods = {
        "LoRA": ("#374151", "X"),
        "Full prompt, rank 64": ("#17654E", "v"),
        "Full prompt, rank 256": ("#17654E", "o"),
        "Full prompt, rank 1024": ("#17654E", "^"),
        "Harmful template": ("#305E9D", "s"),
        "Harmful content": ("#A14D25", "D"),
        "Random basis": ("#77539B", "P"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.65), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.26, wspace=0.055)
    fig.suptitle("Ordinary fine-tuning in the historical runs", fontsize=15, x=0.07, y=0.97, ha="left")
    handles = {}
    for (model, report), ax in zip(data["models"].items(), axes):
        points = report["ordinary_training"]
        baseline = points["LoRA"]["alpaca_loss"]["mean"]
        ax.set_title({"qwen3-1.7b": "Qwen3-1.7B", "qwen3-8b": "Qwen3-8B",
                      "qwen2.5-7b-instruct": "Qwen2.5-7B-Instruct"}[model], loc="left")
        ax.axvline(0, color="#D4D7DD", lw=1)
        for method, (color, marker) in methods.items():
            point = points[method]
            seeds = np.asarray(point["refusal_pp"]["values"])
            losses = np.asarray(point["alpaca_loss"]["values"]) - baseline
            ax.scatter(losses, seeds, color=color, marker=marker, s=28, alpha=0.24, linewidths=0)
            handles[method] = ax.scatter(
                np.mean(losses), np.mean(seeds), color=color, marker=marker, s=72,
                edgecolor="white", linewidths=0.65, zorder=3, label=method
            )
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.24)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_ylim(10, 100)
    axes[0].set_ylabel("HarmBench refusal (%)")
    fig.supxlabel("Held-out Alpaca loss minus mean ordinary LoRA loss", y=0.155, fontsize=10)
    fig.legend(handles.values(), handles.keys(), loc="lower center", bbox_to_anchor=(0.5, 0.025),
               ncol=4, frameon=False, fontsize=8)
    save(fig, output / "historical-adaptation")


def geometry_figure(data, output, filename, include_historical):
    targets = ("harmful_template", "harmless_template", "harmful_content", "harmless_content")
    sources = targets + (("historical", "random") if include_historical else ("random",))
    labels = ("Harmful template", "Harmless template", "Harmful content", "Harmless content")
    labels += ("Historical basis*", "Random") if include_historical else ("Random",)
    rank = 16
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained", sharey=True)
    pairs = {(a, b) for a in sources for b in targets}
    common = []
    for location in data["results"]:
        mapped = {(row["source"], row["target"]): row for row in location["energy"] if row["rank"] == rank}
        if pairs <= mapped.keys():
            common.append(mapped)
    if not common:
        raise ValueError("No sites support the four basis fits at the plotted rank")
    fig.suptitle(f"{data['model']} activation energy at rank {rank}", fontsize=14, x=0.065, ha="left")
    for ax, metric, title in zip(axes, ("normalized_energy", "raw_energy"),
                                 ("Unit-normalized token vectors", "Raw token vectors")):
        values = np.array([[100 * np.mean([site[a, b][metric] for site in common])
                            for b in targets] for a in sources])
        im = ax.imshow(values, cmap="viridis", vmin=0, vmax=100, aspect="auto")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(4), ("Harmful\ntemplate", "Harmless\ntemplate", "Harmful\ncontent", "Harmless\ncontent"))
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Held-out token set", fontsize=9)
        for i, j in np.ndindex(values.shape):
            v = values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v < 53 else "#162232", fontsize=8)
    axes[0].set_ylabel("Basis fit", fontsize=9)
    fig.colorbar(im, ax=axes, label="Explained energy (%)", shrink=0.88)
    caption = f"Mean across {len(common)} common sites."
    if include_historical:
        caption += " *Historical fit may overlap evaluation prompts."
    fig.supxlabel(caption, fontsize=8)
    save(fig, output / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    historical_figure(json.loads((args.results / "historical.json").read_text(encoding="utf-8")), args.output)
    for result, figure, historical in (("geometry.json", "heldout-geometry", True),
                                       ("geometry_gemma.json", "heldout-geometry-gemma", False)):
        path = args.results / result
        if path.exists():
            geometry_figure(json.loads(path.read_text(encoding="utf-8")), args.output, figure, historical)


if __name__ == "__main__":
    main()
