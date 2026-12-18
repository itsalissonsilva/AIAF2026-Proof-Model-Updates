"""Recheck winner margins and intervention reversals for the targeted edit."""
import base64
from fractions import Fraction
import hashlib
import math
import struct

from mech_records import save
from mech_analysis import ROOT, load

F = 10**12


def bounds(pair,z):
    num,den = pair
    assert den>0
    n = math.isqrt((32*F*num)**2//(z**4*den))
    return (n,n+1) if num>=0 else (-n-1,-n)


def effect(full,other,z):
    a,b = bounds(full,z)
    c,d = bounds(other,z)
    return [a-d,b-c]


def main():
    data,main = load("mech_stress"),load("mech_main")
    r = main["rows"]
    meta = data["meta"]
    z = meta["z"]
    assert z==1<<80 and meta["grid"]==1<<22
    assert meta["rev"]==main["meta"]["rev"] and meta["digests"]==r["base"]["digests"]
    stress = r["stress"]
    assert meta["index"]==stress["target_index"]
    raw = [base64.b64decode(v) for v in stress["factors"]]
    assert meta["factors"]==[hashlib.sha256(v).hexdigest() for v in raw]
    factors = []
    for v in raw:
        vals = [x[0]*z for x in struct.iter_unpack("<f",v)]
        assert all(x.is_integer() for x in vals)
        factors.append(list(map(int,vals)))
    assert meta["norm"]==math.prod(sum(t*t for t in v) for v in factors)
    assert Fraction(meta["norm"],z**4)<=Fraction(str(stress["budget"]))**2
    rank = data["rows"]["rank"]
    assert rank["winner"]==r["base"]["winner"]==stress["response"]["winner"]
    assert len(rank["gap"])==len(rank["coeff"])==len(rank["winner"])==256
    h,x = meta["caps"]
    assert h>0 and x>0 and meta["delta"]>=0
    d = 1<<30
    g = meta["grid"]
    rounding = 1024*(Fraction(h+x,2*d)+Fraction(1,4*d*d))
    certified = []
    flips = []
    all_effects = []
    for i,(gap,coeff) in enumerate(zip(rank["gap"],rank["coeff"])):
        movement = Fraction(h*abs(coeff)*meta["delta"],z**4)
        lower = Fraction(gap-3,g)-2*(rounding+movement)
        certified.append(math.floor(lower*F))
        a,b,c,e = data["rows"]["effect"][str(i)]
        before,after = effect(a,b,z),effect(c,e,z)
        all_effects.append([before,after])
        def sign(interval):
            if interval[0]>=F//20:
                return 1
            if interval[1]<=-F//20:
                return -1
            return 0
        if sign(before)*sign(after)==-1 and lower>0 and rank["winner"][i]==r["prompts"][i]["target"]:
            flips.append(i)
    out = dict(grid=F,winner_lower=certified,effect_intervals=all_effects,
               certified_winners=sum(x>0 for x in certified),correct_reversals=flips)
    save(ROOT/"mech_stress_summary.json",out)
    print(out["certified_winners"],min(certified)/F,flips)
    for i in flips:
        print(i,[[v/F for v in pair] for pair in all_effects[i]],r["prompts"][i]["text"])


if __name__=="__main__":
    main()
