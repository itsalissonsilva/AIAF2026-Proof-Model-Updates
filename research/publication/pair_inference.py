"""Paired differences in the fraction of signs preserved throughout each family."""
from pathlib import Path
import json
import numpy as np
from mech_analysis import paired,ci
from mech_records import save


def main():
    root=Path("results")
    def load(k): return json.loads((root/(k+".json")).read_bytes())
    main=load("mech_main")
    tab=dict(load("pair_summary")["decisions"])
    prompts=main["rows"]["prompts"]
    assert len(prompts)==256
    for i in range(0,256,2):
        assert prompts[i]["target"]==prompts[i+1]["rival"] and prompts[i]["rival"]==prompts[i+1]["target"]
    labels=np.array(main["rows"]["task"]["labels"])
    metrics={}
    seeds=sorted(set(x["seed"] for x in main["fits"]))
    for arm in ("plain","random","paired"):
        acc=[]
        rates=[]
        for seed in seeds:
            fit,=[x for x in main["fits"] if x["method"]==arm and x["seed"]==seed]
            acc.append((np.array(fit["test"])==labels).astype(int))
            rates.append([int(tab[f"{seed}/{arm}/{i}"] in ("centered","proof")) for i in range(256)])
        rates=np.array(rates)
        assert rates.shape==(5,256)
        metrics[arm]=(rates,np.array(acc))
    result={}
    for k,(x,y) in metrics.items():
        result[k]=dict(accuracy=float(y.mean()),rate=float(x.mean()),by_seed=x.sum(1).tolist(),
                       coverage_gain=paired(metrics["paired"][0]-x),accuracy_gain=ci(metrics["paired"][1]-y))
    print(result)
    save(root/"pair_inference.json",result)


if __name__=="__main__":
    main()
