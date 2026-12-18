"""A disjoint, four-class adaptation task with a hidden label code."""
import hashlib
import numpy as np
import pandas as pd
import torch

from capture_gemma import encode, one_token
from cloud_gemma import fetch_public

REV_NEWS = "eb185aade064a813bc0b7f42de02595523103ca4"
NEWS_SEEDS = (2203,2341,2477,2593,2683)


TOPIC_SEEDS = (2789,2887,3011,3163,3299)


def articles(model,tok,root,capture,topics=False):
    rng = np.random.default_rng(681173)
    seen = set()
    batches = dict(train=[],dev=[],test=[])
    for split,blocks in (("test",[("test",48)]),("train",[("train",32),("dev",40)])):
        file = root/f"news-{split}.parquet"
        name = f"data/{split}-00000-of-00001.parquet"
        fetch_public(f"https://huggingface.co/datasets/fancyzhx/ag_news/resolve/{REV_NEWS}/{name}", file)
        frame = pd.read_parquet(file)
        for label in range(4):
            indices = iter(rng.permutation(np.flatnonzero(frame.label==label)))
            for key,n in blocks:
                while n:
                    idx = int(next(indices))
                    article = " ".join(frame.iloc[idx]["text"].split())
                    snippet = tok.decode(tok.encode(article,add_special_tokens=False)[:42])
                    ids,_ = encode(tok,"News: "+snippet+"\nReply with the topic code A, B, C or D. Only the code.")
                    if tuple(ids) in seen or len(ids)>96:
                        continue
                    seen.add(tuple(ids))
                    digest = hashlib.sha256(np.asarray(ids,dtype="<i4").tobytes()).hexdigest()
                    batches[key].append((key,f"news/{split}/{idx}/{digest}",label,ids,[]))
                    n -= 1
    if topics:
        # Reconstruct the prior split and exclude its indices and tokenized snippets.
        prior = {r[1].split("/")[1]+"/"+r[1].split("/")[2] for block in batches.values() for r in block}
        batches = dict(train=[],dev=[],test=[])
        rng = np.random.default_rng(119041)
        for split,blocks in (("test",[("test",96)]),("train",[("train",64),("dev",80)])):
            frame = pd.read_parquet(root/f"news-{split}.parquet")
            for label in (1,2):
                indices = iter(rng.permutation(np.flatnonzero(frame.label==label)))
                for key,n in blocks:
                    while n:
                        idx = int(next(indices))
                        if f"{split}/{idx}" in prior:
                            continue
                        article = " ".join(frame.iloc[idx]["text"].split())
                        snippet = tok.decode(tok.encode(article,add_special_tokens=False)[:42])
                        prev,_ = encode(tok,"News: "+snippet+"\nReply with the topic code A, B, C or D. Only the code.")
                        ids,_ = encode(tok,"Classify the news as sports or business. Answer using the label code A or B.\nArticle: "+snippet)
                        if tuple(prev) in seen or tuple(ids) in seen or len(ids)>96:
                            continue
                        seen.add(tuple(ids))
                        digest = hashlib.sha256(np.asarray(ids,dtype="<i4").tobytes()).hexdigest()
                        batches[key].append((key,f"news/{split}/{idx}/{digest}",label-1,ids,[]))
                        n -= 1
    groups = {key:capture(model,tok,rows) for key,rows in batches.items()}
    head = model.lm_head.weight[[one_token(tok,c) for c in ("BA" if topics else "CADB")]]
    return groups,head


def random_basis(template,seed):
    gen = torch.Generator().manual_seed(seed+93617)
    return [torch.linalg.qr(torch.randn(q.shape[1],16,generator=gen,dtype=torch.double),
                            mode="reduced").Q.T.float().to(q.device) for q in template]
