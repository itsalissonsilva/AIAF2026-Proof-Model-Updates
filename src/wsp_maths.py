"""MATH questions and a small answer checker (the same for every model, so comparisons are fair)."""
import re
from fractions import Fraction

TRAIN = ("DigitalLearningGmbH/MATH-lighteval", "data/train-00000-of-00001.parquet", "0530c78699ea5e8eb5530600900e1f328b48acad")
TEST = ("HuggingFaceH4/MATH-500", "test.jsonl", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")
ASK = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def boxed(t: str):
    i = t.rfind("\\boxed")
    if i < 0:
        return None
    j = t.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(t)):
        depth += (t[k] == "{") - (t[k] == "}")
        if depth == 0:
            return t[j + 1:k]
    return None


def norm(a: str) -> str:
    a = re.sub(r"\\(text|mathrm|textbf|mbox|mathbf)\{([^{}]*)\}", r"\2", a)
    a = re.sub(r"\\(left|right|!|,|;|:|\s|quad|displaystyle)", "", a).replace("dfrac", "frac").replace("tfrac", "frac")
    a = re.sub(r"\^\{?\\circ\}?|\\degree|\\%|%|\\\$|\$", "", a)
    a = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", a)
    a = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", a)
    a = re.sub(r"^[a-zA-Z]\s*(=|\\in)\s*", "", a.strip())
    a = re.sub(r"(?<=\d),(?=\d{3}\b)", "", a)
    a = re.sub(r"(?<=\d)\s*(cm|inches|inch|feet|units?|degrees|dollars|cents|meters|square\w*)\^?\d?$", "", a.strip())
    return re.sub(r"\s+", "", a).rstrip(".").lower()


def number(a: str):
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", a)
    try:
        if m:
            return Fraction(int(m[2]), int(m[3])) * (-1 if m[1] else 1)
        return Fraction(a)
    except (ValueError, ZeroDivisionError):
        return None


def right(reply: str, answer: str) -> bool:
    b = boxed(reply)
    if b is None:
        return False
    x, y = norm(b), norm(answer)
    u, v = number(x), number(y)
    return x == y or (u is not None and u == v)


def load():
    """(training questions, test questions) as dicts with problem, solution, answer."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    tr = pd.read_parquet(hf_hub_download(TRAIN[0], TRAIN[1], repo_type="dataset", revision=TRAIN[2]))
    tr = tr[tr.level.isin(["Level 3", "Level 4", "Level 5"])].sample(frac=1, random_state=0)
    te = pd.read_json(hf_hub_download(TEST[0], TEST[1], repo_type="dataset", revision=TEST[2]), lines=True).sample(frac=1, random_state=0)
    test = [{"problem": r.problem, "solution": r.solution, "answer": str(r.answer)} for r in te.itertuples()]
    seen = {t["problem"] for t in test}
    train = [{"problem": r.problem, "solution": r.solution, "answer": boxed(r.solution)} for r in tr.itertuples()]
    return [t for t in train if t["answer"] and t["problem"] not in seen and len(t["solution"]) < 1200], test
