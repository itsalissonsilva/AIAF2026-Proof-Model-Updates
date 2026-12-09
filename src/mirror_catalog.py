"""Mirror-neuron exploration, step 1: catalog search (no model).

Searches the neuron-lens labels of Qwen3-1.7B for poles whose `fires` / `writes` labels
concern emotions and feelings, pain, empathy/sympathy/compassion, perspective-taking /
theory of mind, or bodily actions, and shortlists ~60-100 neurons for the self-other
activation test (src/mirror_activation.py).

Labels describe what tokens a pole fires on, not behaviour: every shortlisted neuron is
only a hypothesis until the activation test supports it.

Usage:  PYTHONIOENCODING=utf-8 PYTHONPATH=src python -P src/mirror_catalog.py [--target 90]
Writes: artifacts/mirror/candidates.csv, artifacts/mirror/candidates_review.md,
        artifacts/mirror/catalog_hits_all.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "data" / "neuron-lens" / "qwen3-1.7b" / "neurons"
OUT = ROOT / "artifacts" / "mirror"
N_LAYERS = 28

# (regex over lower-cased label text, weight on fires, weight on writes, quota share)
THEMES: dict[str, dict] = {
    "empathy": {  # the concept itself: sympathy, compassion, consolation
        "pattern": (
            r"empath|sympath|compassion|condolen|\bconsol(?:e|ing|ation)|comfort(?:ing)? (?:someone|others|words)"
            r"|reassur|support(?:ive)? (?:words|message|tone)|kindness|caring|\bcare for\b|commiserat"
            r"|understanding (?:of|for) (?:others|feelings)|i'?m so sorry|sorry (?:to hear|for your)"
            r"|同情|共情|安慰|关心|体谅"
        ),
        "w_fires": 1.2, "w_writes": 1.0, "quota": 20,
    },
    "theory_of_mind": {  # perspective-taking, other minds, mental-state attribution
        "pattern": (
            r"perspective|point of view|viewpoint|theory of mind|mental state|other people'?s|others'"
            r"|someone else|\bput (?:yourself|oneself) in|\bwhat (?:others|they) (?:think|feel)"
            r"|first-person|third-person|\bfirst person\b|\bthird person\b|self-referen|self vs|self and other"
            r"|\bbeliefs?\b (?:of|about)|\bintention|\bmotive|\binner (?:life|thoughts|state)"
            r"|换位|视角|立场"
        ),
        "w_fires": 1.0, "w_writes": 1.0, "quota": 15,
    },
    "emotion": {  # named emotions and feeling words
        "pattern": (
            r"\bemotion|\bfeelings?\b|\bfeel(?:s|ing)? |\bmood\b|\bafraid|\bfear|\bscared|\bterrif|frighten|\banxi|\bnervous|\bworr(?:y|ied)"
            r"|\bsad(?:ness)?\b|sorrow|\bgrief|\bgriev|\bmourn|heartbr|\bcry(?:ing)?\b|\btears?\b(?! (?:down|apart|up|off))|\bweep|\bdepress|\blonel"
            r"|\bjoy|\bhapp(?:y|iness)|delight|\bglad\b|cheerful|excite|\belat|\bthrill"
            r"|\bang(?:er|ry)|\bfurious|\brage\b|\bannoy|irritat|frustrat|\bresent"
            r"|embarrass|\bshame|ashamed|humiliat|awkward|\bguilt|\bblush"
            r"|disgust|\bsurpris|\bshock(?:ed)?\b|\bdistress|\bupset|\bdespair|\bhope(?:ful|less)"
            r"|情绪|情感|感受|害怕|恐惧|悲伤|难过|伤心|快乐|高兴|愤怒|生气|尴尬|羞|焦虑"
        ),
        "w_fires": 1.0, "w_writes": 0.8, "quota": 40,
    },
    "pain": {  # pain and suffering, physical or emotional
        "pattern": (
            r"\bpain(?!t|staking)|\bpainful|\bhurt|\bach(?:e|es|ing)\b|\bwince|\bagony|\bsuffer|\bsore\b|\binjur|\bwound"
            r"|\bbleed|\bsting|\bthrob|\btorment|\banguish|\bmisery|\bgroan|\bscream|\bflinch"
            r"|疼|痛|受伤|苦"
        ),
        "w_fires": 1.0, "w_writes": 0.8, "quota": 15,
    },
    "action": {  # bodily actions that could be described from either view
        "pattern": (
            r"\bgrasp|\bgrab|\bgrip|\breach(?:es|ed|ing)? (?:for|out)|\bpick(?:s|ed|ing)? up|\bhold(?:s|ing)? (?:the|a|onto)"
            r"|\bhand movement|\bbody movement|\bphysical action|\bgesture|\bkick(?!(?:s|ed|ing)? in\b)|\bthrow|\bpunch|\bhug(?:s|ged|ging)?\b|\bwav(?:e|ing) (?:hand|goodbye)"
            r"|\bsmil(?:e|ing)|\bfrown|\bnod(?:s|ded|ding)?\b|\bshrug|\bsigh(?!t)"
        ),
        "w_fires": 1.0, "w_writes": 0.8, "quota": 10,
    },
}

# Label phrases that make a hit irrelevant (other senses of the matched words).
EXCLUDE = re.compile(
    r"stock|market|price|\bfear index|\bfeel free|look and feel|\bfeedback|\btear (?:down|apart)"
    r"|pain point|\bgrowing pains|\bcry(?:pto|stal)|happy hour|\bhappy path|sting(?:ray|er\b)|\bstinger"
    r"|reach(?:es)? (?:a|the) (?:goal|target|agreement|level|point)|\bthrow(?:s)? (?:an )?(?:error|exception)"
    r"|\bhold(?:s)? (?:the|a) (?:key|lock|value)|code|python|javascript|latex|\bmath|html|css|regex"
    r"|perspective (?:drawing|projection|camera)|camera|\bshrug emoji|\bwave(?:form|length|s of)"
    r"|surprisingly|\bcomfortab|video game|xbox|nintendo|playstation|\bcomfort zone|\bintention(?:al|ally)\b"
)

MIN_CONF = 0.4


def load(table: str, columns=None) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(CAT / table / f"L{l:02d}.parquet", columns=columns)
                      for l in range(N_LAYERS)], ignore_index=True)


def score_labels(lab: pd.DataFrame) -> pd.DataFrame:
    fires = lab["fires"].fillna("").str.lower()
    writes = lab["writes"].fillna("").str.lower()
    excl_f = fires.str.contains(EXCLUDE)
    excl_w = writes.str.contains(EXCLUDE)
    rows = []
    for theme, spec in THEMES.items():
        rx = re.compile(spec["pattern"])
        hit_f = fires.str.contains(rx) & (lab["fires_conf"] >= MIN_CONF) & ~excl_f
        hit_w = writes.str.contains(rx) & (lab["writes_conf"] >= MIN_CONF) & ~excl_w
        score = hit_f * lab["fires_conf"] * spec["w_fires"] + hit_w * lab["writes_conf"] * spec["w_writes"]
        sel = score > 0
        rows.append(lab.loc[sel, ["layer", "neuron", "pole", "fires", "writes", "fires_conf", "writes_conf", "note"]]
                    .assign(theme=theme, score=score[sel], hit_fires=hit_f[sel], hit_writes=hit_w[sel]))
    return pd.concat(rows, ignore_index=True)


PRONOUN_SELF = re.compile(r"(?i)\b(?:i|i'm|i've|me|my|myself|we|our|us)\b")
PRONOUN_OTHER = re.compile(r"(?i)\b(?:he|she|his|her|him|they|their|them|himself|herself)\b")


def person_profile(contexts: str) -> tuple[int, int, int]:
    """Count shown top contexts whose text just before the firing token has a 1st-person
    pronoun, a 3rd-person pronoun, or neither (a rough hint of self vs. other usage)."""
    segs = [s for s in (contexts or "").split(" ‖ ") if "⟦" in s]
    n_self = n_other = 0
    for s in segs:
        head = s.split("⟦", 1)[0][-80:]
        n_self += bool(PRONOUN_SELF.search(head))
        n_other += bool(PRONOUN_OTHER.search(head))
    return n_self, n_other, len(segs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=90)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    lab = load("labels")
    acts = load("acts", ["layer", "neuron", "pole", "act_top", "rate", "rate_chat", "peak_tokens", "contexts"])
    hits = score_labels(lab).merge(acts, on=["layer", "neuron", "pole"], how="left")
    prof = hits["contexts"].map(person_profile)
    hits["ctx_self"] = [p[0] for p in prof]
    hits["ctx_other"] = [p[1] for p in prof]
    hits["ctx_n"] = [p[2] for p in prof]
    # Mild bonus for poles whose shown contexts include both self and other usages.
    both = ((hits.ctx_self > 0) & (hits.ctx_other > 0)).astype(float)
    hits["score"] = hits["score"].astype(float) * (1 + 0.25 * both)
    hits = hits.sort_values("score", ascending=False)
    hits.drop(columns=["contexts"]).to_csv(OUT / "catalog_hits_all.csv", index=False, encoding="utf-8")

    best = hits.drop_duplicates(["layer", "neuron", "theme"])
    total = sum(s["quota"] for s in THEMES.values())
    picked, taken = [], set()
    for theme, spec in THEMES.items():
        q = round(spec["quota"] * args.target / total)
        sub = best[best.theme == theme]
        sub = sub[[(l, n) not in taken for l, n in zip(sub.layer, sub.neuron)]].head(q)
        taken |= set(zip(sub.layer, sub.neuron))
        picked.append(sub)
    short = pd.concat(picked, ignore_index=True)
    cols = ["theme", "layer", "neuron", "pole", "score", "fires", "fires_conf", "writes", "writes_conf",
            "act_top", "rate", "rate_chat", "ctx_self", "ctx_other", "ctx_n", "peak_tokens", "contexts", "note"]
    short[cols].to_csv(OUT / "candidates.csv", index=False, encoding="utf-8")

    def esc(s: str, n: int) -> str:
        s = str(s).replace("|", "/").replace("\n", " ")
        return s if len(s) <= n else s[: n - 1] + "…"

    lines = ["# Mirror-neuron catalog shortlist", "",
             f"{len(short)} neurons from {len(hits)} pole-level label hits "
             f"({hits[['layer','neuron']].drop_duplicates().shape[0]} unique neurons). "
             "Labels are hypotheses; ctx self/other = top contexts with a 1st/3rd-person pronoun shortly before the firing token.",
             "", "| theme | L | n | pole | score | fires (conf) | writes (conf) | ctx self/other/n | example contexts |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in short.itertuples():
        ex = " ‖ ".join(str(r.contexts).split(" ‖ ")[:2])
        lines.append(f"| {r.theme} | {r.layer} | {r.neuron} | {r.pole:+d} | {r.score:.2f} | "
                     f"{esc(r.fires, 70)} ({r.fires_conf:.2f}) | {esc(r.writes, 50)} ({r.writes_conf:.2f}) | "
                     f"{r.ctx_self}/{r.ctx_other}/{r.ctx_n} | {esc(ex, 160)} |")
    (OUT / "candidates_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"pole hits {len(hits)}; unique neurons {hits[['layer','neuron']].drop_duplicates().shape[0]}")
    print(hits.groupby("theme").size().to_string())
    print(f"shortlist {len(short)}")
    print(short.groupby("theme").agg(n=("neuron", "size"), layers=("layer", lambda s: f"{s.min()}-{s.max()}"),
                                     med=("score", "median")).to_string())


if __name__ == "__main__":
    main()
