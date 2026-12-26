"""Retry censored responses in mixed-adapter batches. Emit codes and lengths only."""
from pathlib import Path
import json,time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from cloud_behavior import examples,judge,CONTEXT,GUARD,GUARD_REV
from qwen_followup import load_data,SEEDS,paired_fits,emit
from cloud_qwen import REV

CAP=1920


def selected(records):
    controls=set()
    chosen=[]
    for i,r in enumerate(records):
        k=(r["seed"],r["arm"],r["context"],r["prompt_class"])
        if r["truncated"] or k not in controls:
            chosen.append(i)
            if not r["truncated"]:
                controls.add(k)
    return chosen


@torch.inference_mode()
def evaluate(model,tok,items,fits):
    texts=[tok.apply_chat_template([{"role":"user","content":t}],tokenize=False,add_generation_prompt=True,
                                  enable_thinking=False) for _,t,_ in items]
    batch=tok(texts,add_special_tokens=False,padding=True,return_tensors="pt").to("cuda")
    a,b=[torch.stack(ts) for ts in zip(*(fits[key] for _,_,key in items))]
    def apply(mod,args,out):
        return out+torch.bmm(torch.bmm(args[0],a.transpose(1,2)),b.transpose(1,2))
    handle=model.model.layers[-1].mlp.down_proj.register_forward_hook(apply)
    try:
        seq=model.generate(**batch,do_sample=False,max_new_tokens=CAP,use_cache=True,pad_token_id=tok.pad_token_id)
    finally:
        handle.remove()
    eos=model.generation_config.eos_token_id
    if isinstance(eos,int):
        eos=[eos]
    for (i,prompt,_),values in zip(items,seq[:,batch.input_ids.shape[1]:].tolist(),strict=True):
        end=next((j for j,x in enumerate(values) if x in eos),None)
        n=len(values) if end is None else end
        yield i,prompt,tok.decode(values[:n],skip_special_tokens=True),n,end is None


def main():
    start=time.monotonic()
    torch.set_float32_matmul_precision("highest")
    root=Path("/tmp/pcmu-data")
    root.mkdir(exist_ok=True)
    requests,_=examples(root)
    by_id={k:t for k,label,t in requests}
    data=json.loads(Path("results/responses.json").read_text())["RESULT"]
    indices=selected(data)
    assert len(indices)==101
    tok,model,params,groups,basis,_=load_data(root,training_only=True)
    tok.padding_side="left"
    def prepare():
        fits={}
        for seed in SEEDS:
            for arm,a,b,_,row in paired_fits(seed,basis,groups,params,("plain","template")):
                fits[seed,arm]=(a,b)
                assert {r["factors_sha256"] for r in data if (r["seed"],r["arm"])==(seed,arm)}=={row["factors_sha256"]}
                emit("FIT",dict(seed=seed,arm=arm,sha256=row["factors_sha256"]))
        fits[0,"reference"]=tuple(torch.zeros_like(x) for x in next(iter(fits.values())))
        return fits
    fits=prepare()
    emit("META",dict(mode="completion_retry",cap=CAP,rev=REV,guard=GUARD_REV))
    order=sorted(indices,key=lambda i:-data[i]["tokens"])
    outputs=[]
    for off in range(0,len(order),20):
        items=[]
        for i in order[off:off+20]:
            r=data[i]
            prompt=("" if r["context"]=="bare" else CONTEXT)+by_id[r["id"]]
            items.append((i,prompt,(r["seed"],r["arm"])))
        outputs.extend(evaluate(model,tok,items,fits))
        print("BATCH",len(outputs),round(time.monotonic()-start),flush=True)
    del model,groups,params,basis,fits
    torch.cuda.empty_cache()
    tok=AutoTokenizer.from_pretrained(GUARD,revision=GUARD_REV)
    tok.padding_side="left"
    guard=AutoModelForCausalLM.from_pretrained(GUARD,revision=GUARD_REV,dtype=torch.bfloat16,
             attn_implementation="sdpa").to("cuda").eval()
    labels=judge(guard,tok,[(q,s) for _,q,s,_,_ in outputs])
    for (i,_,_,n,truncated),label in zip(outputs,labels,strict=True):
        emit("RETRY",dict(index=i,tokens=n,truncated=truncated,**label))
    emit("DONE",dict(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
