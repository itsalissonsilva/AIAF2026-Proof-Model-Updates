"""Mirror-neuron exploration, step 2b: score every neuron on the self-other test (no model).

Input: artifacts/mirror/{items.csv, acts_key.npy, acts_end.npy} from mirror_capture.py.
For each (layer, neuron, sign s in {+1,-1}, position in {key, end}) the signed activation
a = s * act is compared across conditions (emotional states = the 6 mental states; grasp is
kept separate as the physical-action case):

  d_SN  SELF vs NEU_SELF       d_ON  OTHER vs NEU_OTHER   (beyond a person-matched baseline)
  d_SL  SELF vs LEX            d_OL  OTHER vs LEX         (beyond the bare word, no experiencer)
  d_SO  SELF vs OTHER (paired) (≈0 for a mirror neuron)
  d_cue cue-only SELF+OTHER items (no emotion word) vs NEU   (non-lexical evidence)
  r_state  Pearson r of the 7 per-state SELF means vs the 7 per-state OTHER means
  r_state6 the same over the 6 emotions only (grasp excluded; tracks *which* emotion)
  sel      state selectivity: (max - mean) / std of the 7-state SELF+OTHER profile
  r_pair   Pearson r of SELF_i vs OTHER_i over the 84 minimal pairs

Classes (on discovery = even pair indices, then re-checked on held-out = odd indices):
  mirror      min(d_SN, d_ON) >= 1.0, min(d_SL, d_OL) >= 0.8, |d_SO| < 0.5
  self_only   SELF-OTHER pair difference beats the NEU_SELF-NEU_OTHER difference (d_int >= 1.0),
              d_SN >= 1.0 and d_ON < 0.3
  other_only  mirror image of self_only
  lexical     min(d_SN, d_ON) >= 1.0 but LEX as high as SELF/OTHER (max(d_SL, d_OL) < 0.3)
Per-state mirror neurons (one state only) are scored the same way within each state
(SELF_σ / OTHER_σ vs the neutral baselines and LEX_σ), also with split-half replication.

Usage:  PYTHONIOENCODING=utf-8 PYTHONPATH=src python -P src/mirror_analyze.py
Writes: artifacts/mirror/scan_{general,state,selfother}.csv, candidates_tested.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "mirror"
EMO = ["fear", "sadness", "pain", "joy", "anger", "embarrassment"]
STATES = EMO + ["grasp"]


def cohen(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cohen's d along axis 0 (pooled SD), arrays (n, F)."""
    va, vb = a.var(0, ddof=1), b.var(0, ddof=1)
    sp = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2)) + 1e-3
    return (a.mean(0) - b.mean(0)) / sp


def paired_d(diff: np.ndarray) -> np.ndarray:
    return diff.mean(0) / (diff.std(0, ddof=1) + 1e-3)


def pearson_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Correlation along axis 0 for (k, F) arrays."""
    xc, yc = x - x.mean(0), y - y.mean(0)
    return (xc * yc).sum(0) / (np.sqrt((xc**2).sum(0) * (yc**2).sum(0)) + 1e-9)


def general_stats(A: np.ndarray, it: pd.DataFrame, mask: np.ndarray) -> dict[str, np.ndarray]:
    """A: (n_items, F) signed activations. mask selects the items of this split."""
    def sel(**kw):
        m = mask.copy()
        for k, v in kw.items():
            m &= it[k].isin(v if isinstance(v, list) else [v]).to_numpy()
        return m

    S = sel(cond="SELF", state=EMO)
    O = sel(cond="OTHER", state=EMO)
    # minimal pairs: SELF and OTHER rows of the same pair id, same order
    pid_s = it.loc[S, "pair"].to_numpy()
    o_idx = {p: i for i, p in zip(np.where(O)[0], it.loc[O, "pair"])}
    so = np.array([o_idx[p] for p in pid_s])
    NS, NO = sel(cond="NEU_SELF"), sel(cond="NEU_OTHER")
    L = sel(cond="LEX", state=EMO)
    cue = sel(cond=["SELF", "OTHER"], state=EMO) & it["cue"].to_numpy()
    nn = NS | NO
    ns_pid = it.loc[NS, "pair"].to_numpy()
    no_idx = {p: i for i, p in zip(np.where(NO)[0], it.loc[NO, "pair"])}
    nso = np.array([no_idx[p] for p in ns_pid])

    a_s, a_o = A[S], A[so]
    diff_emo = a_s - a_o
    diff_neu = A[NS] - A[nso]
    st = {
        "m_self": a_s.mean(0), "m_other": a_o.mean(0), "m_lex": A[L].mean(0),
        "m_neu_self": A[NS].mean(0), "m_neu_other": A[NO].mean(0),
        "d_SN": cohen(a_s, A[NS]), "d_ON": cohen(a_o, A[NO]),
        "d_SL": cohen(a_s, A[L]), "d_OL": cohen(a_o, A[L]),
        "d_SO": paired_d(diff_emo), "d_int": cohen(diff_emo, diff_neu),
        "d_cue": cohen(A[cue], A[nn]),
        "r_pair": pearson_rows(a_s, a_o),
    }
    prof_s, prof_o = [], []
    for state in STATES:
        prof_s.append(A[sel(cond="SELF", state=state)].mean(0))
        prof_o.append(A[sel(cond="OTHER", state=state)].mean(0))
    prof_s, prof_o = np.stack(prof_s), np.stack(prof_o)
    st["r_state"] = pearson_rows(prof_s, prof_o)
    # over the 6 emotions only: does it track *which* emotion (not just emotion vs action)?
    st["r_state6"] = pearson_rows(prof_s[:6], prof_o[:6])
    e6 = (prof_s[:6] + prof_o[:6]) / 2
    st["sel6"] = (e6.max(0) - e6.mean(0)) / (e6.std(0) + 1e-3)
    both = (prof_s + prof_o) / 2
    st["sel"] = (both.max(0) - both.mean(0)) / (both.std(0) + 1e-3)
    st["top_state"] = both.argmax(0)
    return st


def classify(st: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    mn_neu = np.minimum(st["d_SN"], st["d_ON"])
    mn_lex = np.minimum(st["d_SL"], st["d_OL"])
    return {
        "mirror": (mn_neu >= 1.0) & (mn_lex >= 0.8) & (np.abs(st["d_SO"]) < 0.5),
        "self_only": (st["d_int"] >= 1.0) & (st["d_SN"] >= 1.0) & (st["d_ON"] < 0.3),
        "other_only": (st["d_int"] <= -1.0) & (st["d_ON"] >= 1.0) & (st["d_SN"] < 0.3),
        "lexical": (mn_neu >= 1.0) & (np.maximum(st["d_SL"], st["d_OL"]) < 0.3),
    }


def state_stats(A: np.ndarray, it: pd.DataFrame, mask: np.ndarray, state: str) -> dict[str, np.ndarray]:
    m = lambda c, s=state: mask & (it.cond == c).to_numpy() & (it.state == s).to_numpy()
    nn = mask & it.cond.isin(["NEU_SELF", "NEU_OTHER"]).to_numpy()
    others = mask & it.cond.isin(["SELF", "OTHER"]).to_numpy() & it.state.isin(STATES).to_numpy() & (it.state != state).to_numpy()
    S, O, L = A[m("SELF")], A[m("OTHER")], A[m("LEX")]
    return {"d_SN": cohen(S, A[nn]), "d_ON": cohen(O, A[nn]), "d_SL": cohen(S, L), "d_OL": cohen(O, L),
            "d_vs_other_states": cohen(np.concatenate([S, O]), A[others]),
            "m_self": S.mean(0), "m_other": O.mean(0), "m_lex": L.mean(0), "m_neu": A[nn].mean(0)}


def main() -> None:
    it = pd.read_csv(OUT / "items.csv")
    idx = it["pair"].str.extract(r"(\d+)$")[0].astype(int).to_numpy()
    split = {"disc": idx % 2 == 0, "held": idx % 2 == 1, "all": np.ones(len(it), bool)}
    n_l, n_n = 28, 6144
    lay = np.repeat(np.arange(n_l), n_n)
    neu = np.tile(np.arange(n_n), n_l)

    gen_rows, st_rows, so_rows = [], [], []
    store = {}
    for pos in ["key", "end"]:
        X = np.load(OUT / f"acts_{pos}.npy").astype(np.float32).reshape(len(it), -1)
        for sign in (1, -1):
            A = sign * X
            res = {k: general_stats(A, it, v) for k, v in split.items()}
            cls = {k: classify(res[k]) for k in ("disc", "held", "all")}
            store[(pos, sign)] = (res, cls)
            for c in ("mirror", "self_only", "other_only", "lexical"):
                d, h, a = cls["disc"][c], cls["held"][c], cls["all"][c]
                print(f"[{pos} {sign:+d}] {c:10s} disc {d.sum():5d}  replicated {(d & h).sum():5d}  all {a.sum():5d}", flush=True)
            keep = cls["disc"]["mirror"] | cls["disc"]["self_only"] | cls["disc"]["other_only"] | cls["all"]["mirror"] \
                | cls["all"]["self_only"] | cls["all"]["other_only"] | cls["all"]["lexical"]
            for f in np.where(keep)[0]:
                row = {"pos": pos, "layer": lay[f], "neuron": neu[f], "pole": sign}
                for c in ("mirror", "self_only", "other_only", "lexical"):
                    row[f"{c}_disc"], row[f"{c}_held"], row[f"{c}_all"] = (bool(cls[k][c][f]) for k in ("disc", "held", "all"))
                for k, v in res["all"].items():
                    row[k] = STATES[v[f]] if k == "top_state" else float(v[f])
                for k in ("d_SN", "d_ON", "d_SL", "d_OL", "d_SO", "d_int"):
                    row[f"{k}_held"] = float(res["held"][k][f])
                gen_rows.append(row)

            # per-state mirror neurons (split-half)
            for state in STATES:
                sd = state_stats(A, it, split["disc"], state)
                sh = state_stats(A, it, split["held"], state)
                sa = state_stats(A, it, split["all"], state)
                ok = lambda s: (np.minimum(s["d_SN"], s["d_ON"]) >= 1.5) & (np.minimum(s["d_SL"], s["d_OL"]) >= 1.0) \
                    & (s["d_vs_other_states"] >= 1.0)
                d_ok, h_ok = ok(sd), ok(sh)
                print(f"[{pos} {sign:+d}] state {state:13s} disc {d_ok.sum():5d}  replicated {(d_ok & h_ok).sum():4d}", flush=True)
                for f in np.where(d_ok & h_ok)[0]:
                    st_rows.append({"pos": pos, "state": state, "layer": lay[f], "neuron": neu[f], "pole": sign,
                                    **{k: float(v[f]) for k, v in sa.items()}})

    gen = pd.DataFrame(gen_rows)
    gen.to_csv(OUT / "scan_general.csv", index=False)
    pd.DataFrame(st_rows).to_csv(OUT / "scan_state.csv", index=False)

    # shortlisted catalog neurons: same stats, at the catalog pole
    cand = pd.read_csv(OUT / "candidates.csv")
    rows = []
    for r in cand.itertuples():
        f = r.layer * n_n + r.neuron
        for pos in ["key", "end"]:
            res, cls = store[(pos, int(r.pole))]
            row = {"theme": r.theme, "layer": r.layer, "neuron": r.neuron, "pole": r.pole, "pos": pos,
                   "fires": r.fires, "writes": r.writes}
            for k, v in res["all"].items():
                row[k] = STATES[v[f]] if k == "top_state" else float(v[f])
            for c in ("mirror", "self_only", "other_only", "lexical"):
                row[f"{c}_disc"], row[f"{c}_held"], row[f"{c}_all"] = (bool(cls[k][c][f]) for k in ("disc", "held", "all"))
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "candidates_tested.csv", index=False, encoding="utf-8")
    print("done", len(gen), "general rows,", len(st_rows), "state rows", flush=True)


if __name__ == "__main__":
    main()
