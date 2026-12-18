"""Exact query sign tests using sufficient statistics from the query projection."""
from fractions import Fraction
import math
import numpy as np
from mech_analysis import ROOT, SEEDS, load, measures, save, summarize, paired


def inverse(gram):
    n = len(gram)
    m = [[Fraction(v) for v in row]+[Fraction(i==j) for j in range(n)]
         for i,row in enumerate(gram)]
    for i in range(n):
        assert m[i][i]>0
        m[i] = [v/m[i][i] for v in m[i]]
        for j in range(n):
            if j!=i:
                m[j] = [a-m[j][i]*b for a,b in zip(m[j],m[i])]
    assert [row[:n] for row in m]==np.eye(n,dtype=int).tolist()
    return [row[n:] for row in m]


def quad(x,m):
    return sum(a*b*y for a,row in zip(x,m) for b,y in zip(row,x))


def masks(local,records,seed):
    z = local["meta"]["grid"]
    assert z==1<<80
    x = local["rows"][str(seed)]
    base = local["rows"]["base"]
    assert len(x["av"])==len(base["norm"])==len(base["score"])==256
    gram = x["gram"]
    assert len(gram)==4 and gram==[list(row) for row in zip(*gram)]
    inv = inverse(gram)
    b = x["coeff"]
    row = quad(b,gram)
    assert 0<row<=x["whole"]
    vals = []
    for i,(norm,score,av) in enumerate(zip(base["norm"],base["score"],x["av"])):
        assert len(av)==len(b)==4
        q = quad(av,inv)
        assert 0<=q<=norm
        before = score*z
        after = before+sum(a*y for a,y in zip(b,av))
        assert (after-before)**2<=row*q
        assert before*records["base"]["amplitude"][i]>0
        assert after*records[str(seed)]["amplitude"][i]>0
        vals.append([before*after>0,before**2>row*q,before**2>row*norm,
                     before**2>x["whole"]*q])
    return vals,math.sqrt(row)/z**2


def main():
    local = load("mech_local")
    main = load("mech_main")
    query = load("mech_query")
    assert local["meta"]["rev"]==query["meta"]["rev"]
    assert local["meta"]["unit"]==query["meta"]["unit"]
    assert [r["seed"] for r in local["fits"]]==SEEDS
    assert local["fits"]==[{k:r[k] for k in ("seed","choice","sha256")} for r in query["fits"]]
    records = query["rows"]
    base = records["base"]
    targets = np.array([p["target"] for p in main["rows"]["prompts"]])
    data = [records[str(seed)] for seed in SEEDS]
    flags,new = measures(base,np.array(base["ablated"]),data,targets)
    results,norms = zip(*(masks(local,records,s) for s in SEEDS))
    path,family,full,global_norm = np.array(results).transpose(2,0,1)
    assert np.all((~family)|path) and np.all((~full)|family) and np.all((~global_norm)|family)
    certified = family&flags["reversed_correct"]
    stable = flags["stable_correct"]
    out = {k:summarize(v) for k,v in dict(path=path,family=family,all_directions=full,
           matrix_budget=global_norm,path_stable=path&stable,certified_stable=family&stable,
           path_stable_reversal=path&flags["reversed_correct"],certified_reversal=certified,
           certified_large=family&flags["large_correct"],changed_stable=(~path)&stable).items()}
    out["paired_advantage"] = paired(family.astype(float)-full)
    out["row_norms"] = norms
    out["ids"] = {key:[np.flatnonzero(line).tolist() for line in val] for key,val in
                  dict(family=family,path=path,certified_reversal=certified).items()}
    print({k:v for k,v in out.items() if k!="ids"})
    save(ROOT/"mech_local_summary.json",out)


if __name__=="__main__":
    main()
