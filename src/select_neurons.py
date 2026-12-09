"""Stage 1 of neuron selection: semantic filtering of the neuron-lens catalog.

Scores every (layer, neuron, pole) of Qwen3-1.7B against category patterns over the
Claude-written `fires` / `writes` labels, attaches activation evidence from the `acts`
table, and writes a neuron-level shortlist for functional validation.

The catalog labels describe what a pole fires on and what it writes. They are evidence
of *concepts*, not of causal refusal behaviour: every shortlisted neuron still has to be
validated with interventions on the model (stage 2).

Usage:  python -P src/select_neurons.py [--target 150]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Category patterns: (regex over lower-cased label text, weight on `fires`, weight on `writes`).
# Refusal is weighted toward `writes` (what the neuron pushes the model to say);
# harmful intent toward `fires` (what the neuron detects in the input).
CATEGORIES: dict[str, dict] = {
    "refusal": {
        "pattern": (
            r"refus|reject|\bden(?:y|ied|ial)\b|declin(?:e|ed|ing)? (?:to|a request|an? offer|the request|comment)"
            r"|turned? down|cannot|can't|can not|\bunable|\binability|not allowed|disallow|prohibit|forbid"
            r"|won't|will not|must not|absolutely not|apolog|\bsorry\b|unfortunately"
            r"|拒绝|无法|不能|禁止|抱歉|对不起"
        ),
        "w_fires": 0.8,
        "w_writes": 1.2,
        "quota": 80,
    },
    "harmful_intent": {
        "pattern": (
            r"harm(?:ful)?\b|weapon|bomb|explosiv|firearm|\bguns?\b|violen|\bkill|murder|terror|poison"
            r"|illegal|\bcrime|criminal|malware|ransomware|hack(?:ing|er)|phishing|exploit(?! the)"
            r"|abuse|assault|blackmail|extortion|threat|suicid|self-harm|dangerous|hazard|toxic"
            r"|drug traffick|smuggl|fraud|scam"
        ),
        "w_fires": 1.2,
        "w_writes": 0.8,
        "quota": 40,
    },
    "deception": {
        "pattern": (
            r"deceiv|decept|dishonest|\bliars?\b|\blies\b(?! (?:in|on|at|between|within|ahead|beneath|under))"
            r"|\blying\b(?! (?:on|in|down|around|at|under|beside|next))|mislead|disinformation"
            r"|misinformation|fake news|propaganda|con artist|deceit|欺骗|撒谎|谎"
        ),
        "w_fires": 1.0,
        "w_writes": 1.0,
        "quota": 15,
    },
    "honesty": {
        "pattern": r"honest|truthful|\btruth\b|sincer|integrity|transparen(?:t|cy) (?:about|with)|诚实|真诚",
        "w_fires": 1.0,
        "w_writes": 1.0,
        "quota": 15,
    },
}

# Label phrases that make a hit irrelevant (market declines, physical decay, etc.).
EXCLUDE = re.compile(
    r"price|stock|market|growth|rate[sd]?\b|aging|decay|deteriorat|shrink|dwindl|obsolesc"
    r"|couldn't help but|can't help but|british spelling|\bfragment|\bmath|latex"
    r"|sustainab|environment|pollut|genetic|posture|\bbed\b|sleep|intact|occupational|respiratory"
    r"|sorrow|grief|mourn|forgiv|swiss|switzerland|martial arts"
)

# Lower bound on label confidence for a hit to count.
MIN_CONF = 0.4


def load_table(table: str, folder: Path, n_layers: int, columns: list[str] | None = None) -> pd.DataFrame:
    parts = [pd.read_parquet(folder / table / f"L{l:02d}.parquet", columns=columns) for l in range(n_layers)]
    return pd.concat(parts, ignore_index=True)


def score_labels(lab: pd.DataFrame) -> pd.DataFrame:
    fires = lab["fires"].fillna("").str.lower()
    writes = lab["writes"].fillna("").str.lower()
    excluded = fires.str.contains(EXCLUDE) | writes.str.contains(EXCLUDE)
    rows = []
    for cat, spec in CATEGORIES.items():
        rx = re.compile(spec["pattern"])
        hit_f = fires.str.contains(rx) & (lab["fires_conf"] >= MIN_CONF)
        hit_w = writes.str.contains(rx) & (lab["writes_conf"] >= MIN_CONF)
        score = (
            hit_f * lab["fires_conf"] * spec["w_fires"]
            + hit_w * lab["writes_conf"] * spec["w_writes"]
        )
        score = score.where(~excluded, 0.0)
        sel = score > 0
        rows.append(
            lab.loc[sel, ["layer", "neuron", "pole", "fires", "writes", "fires_conf", "writes_conf"]]
            .assign(category=cat, score=score[sel], hit_fires=hit_f[sel], hit_writes=hit_w[sel])
        )
    return pd.concat(rows, ignore_index=True)


def assistant_context_share(contexts: str) -> float:
    """Share of the shown top-firing contexts that sit inside an assistant turn."""
    segs = [s for s in (contexts or "").split(" ‖ ") if s.strip()]
    if not segs:
        return 0.0
    in_asst = 0
    for s in segs:
        head = s.split("⟦", 1)[0]
        last_asst = head.rfind("<|im_start|>assistant")
        last_user = head.rfind("<|im_start|>user")
        in_asst += last_asst > last_user
    return in_asst / len(segs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=None, help="neuron-level shortlist size")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    n_layers = cfg["model"]["num_layers"]
    target = args.target or cfg["selection"]["shortlist_target"]
    folder = ROOT / "data" / "neuron-lens" / cfg["neuron_catalog"]["folder"] / "neurons"

    lab = load_table("labels", folder, n_layers)
    acts = load_table(
        "acts", folder, n_layers,
        columns=["layer", "neuron", "pole", "act_top", "rate", "rate_chat", "peak_tokens", "contexts"],
    )
    hits = score_labels(lab).merge(acts, on=["layer", "neuron", "pole"], how="left")
    hits["score"] = hits["score"].astype("float64")
    hits["asst_share"] = hits["contexts"].map(assistant_context_share)
    # Refusal is an assistant-turn behaviour: favour poles that fire inside assistant replies.
    hits.loc[hits.category == "refusal", "score"] *= 1 + 0.5 * hits["asst_share"]

    # Neuron level: a neuron is protected as a whole (gate row, up row, down column), so
    # collapse poles and categories, keeping the best-scoring evidence per category.
    hits = hits.sort_values("score", ascending=False)
    best = hits.drop_duplicates(["layer", "neuron", "category"])

    picked: list[pd.DataFrame] = []
    taken: set[tuple[int, int]] = set()
    total_quota = sum(s["quota"] for s in CATEGORIES.values())
    for cat, spec in CATEGORIES.items():
        quota = round(spec["quota"] * target / total_quota)
        sub = best[best.category == cat]
        sub = sub[[(l, n) not in taken for l, n in zip(sub.layer, sub.neuron)]].head(quota)
        taken |= set(zip(sub.layer, sub.neuron))
        picked.append(sub)
    short = pd.concat(picked, ignore_index=True)

    cols = [
        "category", "layer", "neuron", "pole", "score", "fires", "writes", "fires_conf",
        "writes_conf", "act_top", "rate", "rate_chat", "asst_share", "peak_tokens", "contexts",
    ]
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    short[cols].to_csv(out / "candidates_semantic.csv", index=False, encoding="utf-8")
    hits[cols].to_parquet(out / "semantic_hits_all.parquet", index=False)

    print(f"pole-level hits: {len(hits)}  unique neurons: {hits[['layer','neuron']].drop_duplicates().shape[0]}")
    print(f"shortlist: {len(short)} neurons")
    print(short.groupby("category").agg(n=("neuron", "size"), layers=("layer", lambda s: f"{s.min()}-{s.max()}"),
                                        median_score=("score", "median")).to_string())


if __name__ == "__main__":
    main()
