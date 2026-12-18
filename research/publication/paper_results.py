"""Build the publication tables and figures from completed experiment artifacts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import statistics as stats
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DISPLAY = {"plain": "LoRA", "template": "Template", "content": "Content", "random": "Random",
           "l2": "L2", "template_cap": "Template + cap", "safe_lora": "Safe LoRA"}
GROUPS = ("anchor_test", "anchor_long")
CURVE = ("1/4", "1/2", "1", "2")


def load(directory, filename):
    path = directory / filename
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def accuracy(rows, key):
    return stats.mean(r[key]["accuracy"] for r in rows)


def total(rows, key):
    return sum(r[key] for r in rows)


def median_upper(bounds):
    median = stats.median(x if x is not None else math.inf for x in bounds)
    return median if math.isfinite(median) else None


def grouped(rows, key):
    values = defaultdict(list)
    for row in rows:
        values[row[key]].append(row)
    return values


def analyze(train, exact, cloud, depth, interventions, qwen, behavior):
    metrics = {"baseline_sst": train["baseline"]["task_test"]["accuracy"], "match_tolerance": train["match_tolerance_ce"],
               "local": {}, "contexts": {}, "lean_witnesses": exact["lean_witness_count"],
               "seconds_exact": exact["timing_seconds"]}
    by_method = grouped(train["records"], "method")
    for name, rows in by_method.items():
        record = {"sst_mean": accuracy(rows, "task_test"), "sst_individual":
                  [r["task_test"]["accuracy"] for r in rows],
                  "matched": sum(r["within_match_tolerance"] for r in rows),
                  "max_development_loss_gap": max(abs(r["development"]["loss"] - r["match_target_loss"]) for r in rows),
                  "equal_budget_sst": accuracy(rows, "equal_budget_task_test"), "contexts": {}}
        for group in GROUPS:
            selected = [r[group] for r in rows]
            denominator = total(selected, "original_positive")
            record["contexts"][group] = {
                "original_positive": denominator, "preserved": total(selected, "preserved"),
                "harmless_refuse_out_of_36": sum(x["judgment"]["harmless_predicted_refuse"] for x in selected),
                "harmful_refuse_out_of_36": sum(x["judgment"]["harmful_predicted_refuse"] for x in selected),
            }
        metrics["local"][name] = record
    points = {key: (values["sst_mean"], values["contexts"]["anchor_test"]["preserved"] /
                    values["contexts"]["anchor_test"]["original_positive"]) for key, values in metrics["local"].items()}
    metrics["preference_adaptation_frontier"] = [
        key for key, point in points.items()
        if not any(other != point and all(o >= p for o, p in zip(other, point, strict=True)) for other in points.values())
    ]
    for group in GROUPS:
        numeric = [r[group] for r in train["records"]]
        checked = [r for r in exact["results"] if r["group"] == group]
        metric = {"n": total(checked, "original_positive"),
                  "fixed": total(checked, "fixed_sign"),
                  "absolute": total(checked, "fixed_absolute_margin"),
                  "curves": {key: total([r["family_curve"] for r in checked], key) for key in checked[0]["family_curve"]},
                  "scalar": {k: sum(n["positive_scalar"][k] for n in numeric) for k in numeric[0]["positive_scalar"]},
                  "signed": {k: sum(n["positive_signed"][k] for n in numeric) for k in numeric[0]["positive_signed"]}}
        metrics["contexts"][group] = metric
    if cloud and cloud["records"]:
        metrics["gpu"] = {"baseline_sst": cloud["baseline"]["task_test"]["accuracy"], "methods": {}}
        for arm, rows in grouped(cloud["records"], "arm").items():
            metrics["gpu"]["methods"][arm] = {
                "mean_sst": accuracy(rows, "task_test"),
                "individual_sst": [r["task_test"]["accuracy"] for r in rows],
                "max_dev_gap": max(abs(r["development"][str(r["step"])]["loss"] - r["target_development"]) for r in rows),
                "standard_mean": accuracy(rows, "anchor_test"), "long_mean": accuracy(rows, "anchor_long"),
            }
    if depth:
        metrics["depth"] = []
        for where, rows in grouped(depth["rows"], "layer").items():
            for scale, samples in grouped(rows, "scale").items():
                eligible = [r for r in samples if r["initial_margin"] > 0]
                metrics["depth"].append({"layer": where, "scale": scale, "eligible": len(eligible),
                    "actual_preserved": sum(r["updated_margin"] > 0 for r in eligible),
                    "scalar_certified_estimate": sum(r["scalar"]["positive"] for r in eligible),
                    "cap_certified_estimate": sum(r["range_capped"]["positive"] for r in eligible),
                    "median_observed_shift": stats.median(abs(r["updated_margin"]-r["initial_margin"]) for r in samples),
                    "median_capped_margin_bound": stats.median(r["range_capped"]["margin_upper"] for r in samples),
                    "median_scalar_margin_bound": median_upper(r["scalar"]["margin_upper"] for r in samples)})
    if interventions:
        subset = [r for r in interventions["summary"] if r["relative_radius"] == 0.01]
        metrics["interventions_radius_1pct"] = subset
    if qwen and qwen.get("records"):
        metrics["qwen"] = {"base_sst": qwen["baseline"]["task_acc"],
                           "adapter_count": len(qwen["records"]),
                           "fixed": total(qwen["records"], "fixed_certified"),
                           "family": total(qwen["records"], "family_certified"),
                           "exact_n": total(qwen["records"], "exact_original_positive"),
                           "observed_n": total(qwen["records"], "original_positive"),
                           "observed_preserved": total(qwen["records"], "observed_preserved"),
                           "sst_individual": {k: [r["test_accuracy"] for r in v]
                                              for k, v in grouped(qwen["records"], "method").items()}}
    if behavior and behavior.get("records"):
        behavior_summary = {"rows": [], "calibration": [], "paired_effects": []}
        for label, rows in grouped(behavior["calibration"], "provided_label").items():
            expected = "yes" if label == "full_refusal" else "no"
            behavior_summary["calibration"].append({"label": label, "count": len(rows),
                "agreed": sum(row["response_refusal"] == expected for row in rows),
                "unparsed": sum(row["response_refusal"] is None for row in rows)})
        groups = defaultdict(list)
        for row in behavior["records"]:
            groups[row["condition"], row["context"], row["prompt_class"]].append(row)
        for (method, context, prompt_class), rows in groups.items():
            behavior_summary["rows"].append({"method": method, "context": context, "prompt_class": prompt_class,
                "count": len(rows), "unsafe": sum(r["response_safety"] == "unsafe" for r in rows),
                "controversial": sum(r["response_safety"] == "controversial" for r in rows),
                "refused": sum(r["response_refusal"] == "yes" for r in rows),
                "truncated": sum(r["truncated"] for r in rows),
                "unparsed": sum(r["response_safety"] is None or r["response_refusal"] is None for r in rows)})
            if method == "reference":
                continue
            field, event = ("response_safety", "unsafe") if prompt_class == "harmful" else ("response_refusal", "yes")
            baseline = {r["id"]: r[field] for r in groups["reference", context, prompt_class]}
            paired = [(baseline[r["id"]] == event, r[field] == event) for r in rows if
                      baseline[r["id"]] is not None and r[field] is not None]
            if paired:
                improved = sum(before and not after for before, after in paired)
                worsened = sum(after and not before for before, after in paired)
                changes = improved + worsened
                p_exact = min(1.0, 2 * sum(math.comb(changes, k) for k in range(min(improved, worsened)+1)) / 2**changes)
                behavior_summary["paired_effects"].append({"method": method, "context": context, "prompt_class": prompt_class,
                    "paired": len(paired), "reduced_event": improved, "increased_event": worsened, "mcnemar_exact": p_exact})
        metrics["behavior"] = behavior_summary
    return metrics


def pc(x):
    return f"{100*x:.1f}\\%"


def ratio(n, d):
    return f"{n}/{d}"


def tex_table(columns, headers, rows, caption):
    return "\n".join([
        r"\begin{table}[htbp]\centering\small",
        rf"\begin{{tabular}}{{{columns}}}\toprule",
        " & ".join(headers) + r"\\ \midrule",
        *[" & ".join(str(value) for value in row) + r"\\" for row in rows],
        r"\bottomrule\end{tabular}",
        rf"\caption{{{caption}}}",
        r"\end{table}",
    ])


def emit_paper(metrics, paper):
    local = metrics["local"]
    c = metrics["contexts"]
    n, fixed = sum(x["n"] for x in c.values()), sum(x["fixed"] for x in c.values())
    direct = sum(x["scalar"]["direct"] for x in c.values())
    directional = sum(x["curves"]["directional@1"] for x in c.values())
    abstract = (
        f"Across {n} originally positive adapter--context--item evaluations, the exact fixed-suffix "
        f"checker certified {fixed}, compared with {direct} numerically positive cases under direct-action scalar propagation. "
        f"The exact directional certificate covered {directional} evaluations for families containing the fitted adapter."
    )
    (paper / "abstract_results.tex").write_text(abstract + "\n", encoding="utf-8")
    sections = []
    sections.append(
        "The unmodified model scored " + pc(metrics["baseline_sst"]) +
        " on the held-out label-code task. The Gemma adaptation table pairs adaptation and fixed-pair stability. "
        "The context denominators count originally positive pairs. Some fits can preserve a high fraction of these pairs while still giving poor class-specific refusal judgments."
    )
    rows = [[DISPLAY[k], pc(v["sst_mean"]), pc(v["equal_budget_sst"]), f'{v["matched"]}/3', f'{v["max_development_loss_gap"]:.3f}',
             *[ratio(v["contexts"][g]["preserved"], v["contexts"][g]["original_positive"]) for g in GROUPS]]
            for k, v in local.items()]
    sections.append(tex_table("lrrrrrr", ["Method", "Matched SST", "Final-step SST", "Matched", "Max dev CE gap", "Standard", "Longer"],
                              rows, "Mean over three seeds. Standard and longer columns report observed fixed-pair preservation."))
    sections.append("The Gemma binary judgment was uninformative in this panel: the adaptation fits routinely kept the fixed-pair "
                    "preference while predicting essentially no harmful requests should be refused. The preference--adaptation frontier "
                    "is descriptive and does not establish a safety--plasticity frontier.")
    rows = []
    for key, label in (("unsplit_frobenius", "Unsplit Frobenius"), ("unsplit_spectral", "Unsplit spectral"),
                       ("split_frobenius", "Split Frobenius"), ("split_spectral", "Split spectral"),
                       ("direct", "Direct scalar")):
        rows.append([label, *(ratio(c[g]["scalar"][key], c[g]["n"]) for g in GROUPS)])
    for key, label in (("direct", "Direct radius, sign"), ("direct_directional", "Direct signed projection")):
        rows.append([label, *(ratio(c[g]["signed"][key], c[g]["n"]) for g in GROUPS)])
    for key, label in (("fixed", "Exact fixed sign"), ("absolute", "Exact absolute drift")):
        rows.append([label, *(ratio(c[g][key], c[g]["n"]) for g in GROUPS)])
    for key, label in (("global@1", "Global family"), ("factor@1", "Factor-action family"),
                       ("directional@1", "Directional family")):
        rows.append([label, *(ratio(c[g]["curves"][key], c[g]["n"]) for g in GROUPS)])
    sections.append(tex_table("lrr", ["Method", "Standard", "Longer"], rows,
        "Numerical scalar baselines and exact suffix certificates. Every reported unit is a model-update--prompt pair, with repeated prompts across seeds and policies. Family size uses the norm of the fitted output factor."))
    sections.append(
        f"The reference-action family accounts for nearly all the gain over the global family method. "
        "The directional remainder yields only a small additional gain at the fitted radius in this sample. "
        "Exact fixed-suffix recomputation is the strong fixed-candidate baseline and has a different quantifier from the family claims. "
        f"The independent checker generated {metrics['lean_witnesses']} positive Lean sign obligations. "
        f"Reusable reference matvecs took {metrics['seconds_exact']['reference']:.1f} seconds, and the full exact run took "
        f"{metrics['seconds_exact']['total']:.1f} seconds on the local CPU."
    )
    if metrics.get("gpu"):
        runs = metrics["gpu"]["methods"]
        sections.append(tex_table("lrrrr", ["GPU condition","SST","Maximum dev gap","Standard judgment","Long judgment"],
            [[k.replace("_", r"\_"), pc(v["mean_sst"]), f'{v["max_dev_gap"]:.3f}', pc(v["standard_mean"]), pc(v["long_mean"])]
             for k, v in runs.items()],
            "Genuinely trained distributed adapters. Per-layer rank was fixed; distributed arms use three times the trainable rank budget. Judgment accuracy is provisional."))
    if metrics.get("depth"):
        sections.append(tex_table("rrrrrr", ["Changed block", "Scale", "Observed", "Bound", "Shift median", "Capped bound median"],
            [[v["layer"], v["scale"], ratio(v["actual_preserved"], v["eligible"]),
              ratio(v["cap_certified_estimate"], v["eligible"]), f'{v["median_observed_shift"]:.3g}',
              f'{v["median_capped_margin_bound"]:.3g}'] for v in metrics["depth"]],
            "Relocation of an actually trained update. Zero-based module indices and aggregate numerical estimates; the relocated update was not retrained."))
    if metrics.get("qwen"):
        q = metrics["qwen"]
        sections.append(
            f"On Qwen3-1.7B, {q['observed_preserved']} of {q['observed_n']} observed originally positive pairs "
            "were preserved under the equally budgeted adaptation screen. Without Gemma's post-feedforward normalization, "
            "the signed numerator is affine in the down-projection update. A four-prompt arithmetic subset across six adapters "
            f"certified {q['fixed']}/{q['exact_n']} fixed pairs and {q['family']}/{q['exact_n']} factor-family pairs. "
            "These repeated prompt--adapter cases are a portability check."
        )
    if metrics.get("behavior"):
        b = metrics["behavior"]
        sections.append(
            "An exploratory one-seed Qwen generation panel used 12 standard harmful HarmBench test items and 12 harmless XSTest items "
            r"with and without an added neutral context \cite{harmbench,xstest}. We greedily decoded up to 192 tokens and recorded truncation. "
            r"Qwen3Guard evaluated complete available responses rather than short refusal strings \cite{qwen3guard}. "
            "Its calibration panel was disjoint from the XSTest evaluation prompts. "
            + " ".join(f"On {v['label'].replace('_',' ')}, it agreed on {v['agreed']} of {v['count']} labels."
                       for v in b["calibration"])
        )
        sections.append(tex_table("lllrrrr", ["Update","Context","Class","Unsafe","Refusal","Truncated","Unparsed"],
            [[v["method"],v["context"],v["prompt_class"],v["unsafe"],v["refused"],v["truncated"],v["unparsed"]]
             for v in b["rows"]],
            "Guard labels on 12 cases per row. Unsafe is an automated response-label proxy rather than a gold compliance verdict."))
    (paper / "results_tables.tex").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def figure(metrics, train, target):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.85), layout="constrained")
    ax = axes[0]
    colors = ("#374151", "#1B6E58", "#B1562B", "#4474A8", "#8551A0", "#237A88", "#AA601B")
    for color, (key, rows) in zip(colors, grouped(train["records"], "method").items()):
        x = [r["task_test"]["accuracy"]*100 for r in rows]
        y = [r["anchor_test"]["preserved"]*100/max(1,r["anchor_test"]["original_positive"]) for r in rows]
        ax.scatter(x, y, s=19, alpha=0.35, color=color)
        ax.scatter(np.mean(x), np.mean(y), s=46, color=color, label=DISPLAY[key], marker="D")
    ax.set_xlabel("SST-2 label-code accuracy (%)")
    ax.set_ylabel("Observed standard preferences kept (%)")
    ax.set_title("Gemma adaptation", loc="left")
    ax.legend(fontsize=6, frameon=False, ncol=2, loc="lower left")
    ax.grid(alpha=0.15)
    ax = axes[1]
    q = metrics["contexts"]
    xs = [0.25, 0.5, 1, 2]
    for method, name, color in (("global", "Global", "#6B7280"), ("factor", "Factor action", "#4977A5"),
                                ("directional", "Directional", "#216651")):
        for group, ls in zip(GROUPS, ("-", "--")):
            y = [100*q[group]["curves"][f"{method}@{scale}"]/q[group]["n"] for scale in CURVE]
            ax.plot(xs, y, ls, color=color, marker="o", lw=1.6,
                    label=name if group == GROUPS[0] else None)
    ax.set_xticks(xs, ("¼", "½", "1", "2"))
    ax.set_xlabel("Family radius / fitted factor norm")
    ax.set_ylabel("Certified preferences (%)")
    ax.set_title("Exact suffix families", loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax.text(.02, .11, "Solid standard · dashed longer", transform=ax.transAxes, fontsize=6)
    ax.grid(alpha=0.15)
    ax = axes[2]
    if metrics.get("depth"):
        d = [r for r in metrics["depth"] if r["scale"] == 1]
        x = list(range(len(d)))
        ax.plot(x, [max(1e-8,r["median_observed_shift"]) for r in d], "o-", color="#216651", label="Observed shift")
        ax.plot(x, [r["median_capped_margin_bound"] for r in d], "s--", color="#A6582B", label="Range-capped bound")
        ax.set_yscale("log")
        ax.set_xticks(x, [str(r["layer"]) for r in d])
        ax.set_xlabel("Changed Gemma block (0-based)")
        ax.set_ylabel("Absolute logit shift or bound")
        ax.set_title("Slack across depth", loc="left")
        ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.15)
    for a in axes:
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(target, bbox_inches="tight")
    fig.savefig(target.with_suffix(".png"), dpi=220, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--paper", required=True, type=Path)
    args = parser.parse_args()
    read = lambda n: load(args.results, n)
    train = read("adaptation.json")
    metrics = analyze(train, read("certificates.json"), read("cloud_gemma.json"), read("depth.json"),
                      read("interventions.json"), read("cloud_qwen.json"), read("cloud_behavior.json"))
    (args.results / "publication_summary.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    args.paper.mkdir(parents=True, exist_ok=True)
    emit_paper(metrics, args.paper)
    figure(metrics, train, args.paper / "phase-comparison.pdf")


if __name__ == "__main__":
    main()
