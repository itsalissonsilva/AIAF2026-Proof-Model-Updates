"""Draw the two fixed-read examples from archived screen and full replay records."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
from native_analysis import D,load


def values(name,key,unit):
    data=load(name)
    rows=data["rows"]
    j=data["meta"]["units"].index(unit)
    x,y=[np.array(rows[k]["values"]) for k in ("base",key)]
    keep=(x[:,0]==y[:,0])&(x[:,0]==[p["target"] for p in rows["prompts"]])
    a,b=[v[:,2]-v[:,3+j] for v in (x,y)]
    events=json.loads((D/(name+"_summary.json")).read_bytes())["events"]
    hits=np.zeros(len(a),dtype=bool)
    for e in events:
        if e["key"]==key and e["unit"]==unit:
            i=e["i"]
            hits[i]=True
            a[i],b[i]=e["base"],e["post"]
    assert np.array_equal(hits,keep&(a*b<0)&(np.minimum(abs(a),abs(b))>=.05))
    return a[keep],b[keep],hits[keep]


def main(out=Path("paper")):
    colors=dict(ink="#172f45",muted="#4e6376",rule="#acbbc5",wash="#def3ed",point="#375f89",hit="#aa390b")
    plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.unicode_minus":True})
    fig,axes=plt.subplots(1,2,figsize=(7.06,2.64))
    fig.subplots_adjust(left=.097,right=.976,top=.85,bottom=.202,wspace=.33)
    for ax,model,run,key,unit,xlim,ylim,yticks,expected in [
        (axes[0],"0.8B","native_final_small","9222/4",1548,.13,.09,[-.05,0,.05],(507,3)),
        (axes[1],"2B","native_again_large","9118/4",1544,.103,.35,[-.3,-.2,-.1,0,.1,.2,.3],(385,5))]:
        x,y,m=values(run,key,unit)
        assert (len(x),m.sum())==expected
        assert abs(x).max()<xlim and abs(y).max()<ylim
        ax.set_xlim(-xlim,xlim)
        ax.set_ylim(-ylim,ylim)
        ax.set_xticks([-.1,-.05,0,.05,.1])
        ax.set_yticks(yticks)
        for a in (ax.xaxis,ax.yaxis):
            a.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}".replace("-","−")))
        for a,b in [(-xlim,.05),(.05,-ylim)]:
            ax.add_patch(Rectangle((a,b),xlim-.05,ylim-.05,facecolor=colors["wash"],edgecolor="none",zorder=0))
        for t in (-.05,.05):
            ax.axhline(t,lw=.56,dashes=[3,2],color="#629688",zorder=1)
            ax.axvline(t,lw=.56,dashes=[3,2],color="#629688",zorder=1)
        ax.axhline(0,lw=.55,color=colors["rule"],zorder=1)
        ax.axvline(0,lw=.55,color=colors["rule"],zorder=1)
        for sp in ax.spines.values():
            sp.set_linewidth(.5)
            sp.set_color(colors["rule"])
        ax.scatter(x[~m],y[~m],s=7,c=colors["point"],edgecolors="none",alpha=.43,zorder=2)
        ax.scatter(x[m],y[m],s=24,c=colors["hit"],edgecolors="white",linewidths=.52,zorder=3)
        ax.tick_params(length=2,pad=3,labelsize=7.6,color=colors["rule"],labelcolor=colors["muted"])
        ax.set_title(f"{model}   ·   Coordinate {unit%128}",loc="left",weight="bold",fontsize=9,color=colors["ink"],pad=8)
        ax.set_title(f"{m.sum()} of {len(x)}",loc="right",fontsize=8.6,color=colors["hit"],pad=8)
        ax.set_xlabel("Frozen effect (logits)",color=colors["ink"],labelpad=5)
    axes[0].set_ylabel("Updated effect (logits)",color=colors["ink"],labelpad=5)
    fig.savefig(out/"native.pdf",metadata={"Title":"Read effects on correct retrieval answers","CreationDate":None})
    fig.savefig(out/"native.png",dpi=240)
    plt.close(fig)


if __name__=="__main__":
    main()
