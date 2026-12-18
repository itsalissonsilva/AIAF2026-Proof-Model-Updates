"""Draw paired-seed results from the development-accuracy replication."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT/"results/replicate.json").read_text())
    observed = [r for r in data["FIT"] if r["strategy"]=="accuracy"]
    anchors = [r for r in data["RESULT"] if r["strategy"]=="accuracy" and r["metric"]=="common"]
    labels = np.asarray(data["MANIFEST"][0]["labels"])
    assert [(r["arm"],r["seed"]) for r in observed] == [(r["arm"],r["seed"]) for r in anchors]
    y = np.asarray([r["test"] for r in observed])
    m = np.asarray([r["values"] for r in anchors])
    panels = ((y == labels).mean(1), (m[:,:80] > 0).mean(1), (m[:,80:] > 0).mean(1))
    names = ("Held-out accuracy", "Standard context", "Longer context")
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 3.15), sharey=True)
    for index, (ax, values, name) in enumerate(zip(axes,panels,names,strict=True)):
        pairs = values.reshape(-1,2) * 100
        ax.grid(axis="y", color="#dde5eb", lw=.6)
        ax.set_axisbelow(True)
        for x, pair in zip(np.linspace(-.06,.06,len(pairs)),pairs,strict=True):
            ax.plot([x,1+x],pair,color="#8395a2",linewidth=.9,zorder=1)
            ax.scatter([x,1+x],pair,c=["#395b92","#00806a"],s=21,zorder=3,edgecolors="white",linewidths=.45)
        for k,mean in enumerate(pairs.mean(0)):
            ax.text(k, max(pairs[:,k])+6, f"{mean:.2f}%",ha="center",fontsize=9,weight="bold")
        ax.set_xlim(-.35,1.35)
        ax.set_ylim(-3,114)
        ax.set_yticks([0,25,50,75,100])
        ax.set_xticks([0,1],["Plain","Template"])
        ax.set_title(name,fontsize=10,weight="bold",color="#18354b",pad=9)
        ax.tick_params(length=0,labelsize=9,pad=5)
        for edge in ax.spines.values():
            edge.set_visible(False)
    axes[0].set_ylabel("Percent",fontsize=9)
    fig.tight_layout(w_pad=1.7)
    fig.savefig(ROOT/"paper/paired.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
