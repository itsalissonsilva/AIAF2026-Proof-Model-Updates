"""Build the two validation panels directly from replayed summaries."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    def load(k): return json.loads(Path("results/"+k+".json").read_bytes())
    old=load("pair_inference")
    fresh=load("holdout_summary")
    events=load("confirm_summary")["scaled"]["cases"]
    navy,green,gray="#193554","#007d70","#495465"
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"font.family":"DejaVu Sans",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.edgecolor":"#9caaba","xtick.color":gray,"ytick.color":gray})
    fig,(a,b)=plt.subplots(1,2,figsize=(8.3,2.88),gridspec_kw={"width_ratios":[1,1.12]})
    fig.subplots_adjust(left=.135,right=.979,top=.805,bottom=.235,wspace=.34)
    a.set_title("A   Paired protection",loc="left",fontsize=11,fontweight="bold",color=navy,pad=20)
    a.text(0,1.055,"Change in sign preservation",transform=a.transAxes,color=gray,fontsize=9)
    a.axvline(0,color="#9caaba",lw=.9,zorder=1)
    for i,key in enumerate(("plain","random")):
        for j,group in enumerate((old[key]["coverage_gain"],fresh[key]["low_gain"])):
            y=4-2.3*i-.94*j
            center=100*group["mean"]
            l,r=np.array(group["interval"])*100
            col=[navy,green][j]
            a.plot([l,r],[y,y],color=col,lw=1.8)
            a.scatter(center,y,s=31,color=col,marker="os"[j],edgecolor="white",linewidth=.5,zorder=3)
            a.text(center,y+.22,f"{center:+.2f}",fontsize=8,ha="center",color=col)
    a.set_yticks([4,3.06,1.7,.76],["Original","New lists","Original","New lists"])
    for y,lab in [(3.53,"vs ordinary"),(1.23,"vs random")]:
        a.text(-.335,y,lab,transform=a.get_yaxis_transform(),ha="right",va="center",rotation=90,
               fontsize=7.5,color=navy,weight="bold")
    a.set_ylim(.22,4.69)
    a.set_xlim(-5,31)
    a.set_xticks([-5,0,10,20,30])
    a.set_xlabel("Percentage points",color=gray)
    a.tick_params(axis="y",length=0)
    a.axhline(2.51,color="#dde4ec",lw=.8,zorder=0)
    b.set_title("B   The same read in a different head output",loc="left",fontsize=10.1,fontweight="bold",color=navy,pad=20)
    b.text(0,1.055,"22 reversals after rescaling the query update",transform=b.transAxes,color=gray,fontsize=9)
    x=np.arange(4)
    b.axhspan(-.05,.05,color="#eff3f6",zorder=0)
    b.axhline(0,lw=.9,color="#9caaba",zorder=1)
    keys=["base","read","rest","post"]
    for j,case in enumerate(events):
        v=case["effects"]
        assert v["base"]*v["post"]<0 and v["base"]*v["read"]>0 and v["rest"]*v["post"]>0
        vals=[v[k] for k in keys]
        xx=x+.23*(j/(len(events)-1)-.5)
        b.plot(xx,vals,lw=.6,color="#9caaba",alpha=.45,zorder=2)
        b.scatter(xx,vals,c=[navy,navy,green,green],s=12,zorder=3,alpha=.82,linewidth=.3,edgecolor="white")
    b.set_xticks(x,["Base","Read only","Rest of head","Adapted"],fontsize=8)
    b.set_xlim(-.38,3.38)
    b.set_ylabel("Effect on margin (logits)",color=gray)
    b.tick_params(axis="y",length=0)
    b.set_xlabel("Source of the change at the last token",color=gray)
    fig.savefig(sys.argv[1] if len(sys.argv)>1 else "paper/validation.pdf",bbox_inches="tight",pad_inches=.04,
                metadata={"CreationDate":None,"Title":"Sign preservation and head substitutions"})


if __name__=="__main__":
    main()
