"""Plot decision-margin dependence and training-seed variation for the primary fits."""
import json
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

data = json.loads(Path("results/joint_main.json").read_text())
rows = data["rows"]
fig,axs = plt.subplots(1,3,figsize=(7.1,2.37),gridspec_kw={"width_ratios":[1.05,1.05,1.17]})
fig.subplots_adjust(left=.067,right=.974,bottom=.29,top=.82,wspace=.30)
fig.set_facecolor("white")
navy,teal,gold,gray = "#163c5d","#007f76","#b55922","#607187"
for p,src in enumerate(("wiki","lambada")):
    ax = axs[p]
    ids = np.argsort(rows[src]["clearance"])
    arms = [rows[f"{src}/{seed}/{arm}"] for seed in data["meta"]["seeds"] for arm in ("plain","template")]
    for deg,j,label,color,shape in (("3",0,"Cubic",navy,"o"),("1",0,"First order",gold,"s"),
                                  ("3",2,"Radius",gray,"^"),("3",1,"Wider family",teal,"D")):
        scores = np.array([r[deg]["positive"] for r in arms])[:,:,j]
        pct = scores[:,ids].reshape(len(arms),4,-1).mean((0,2))*100
        ax.plot(np.arange(4),pct,marker=shape,color=color,lw=1.45,ms=3.6,label=label)
    ax.set(xticks=range(4),xticklabels=["Q1","Q2","Q3","Q4"],ylim=(-3,105),yticks=[0,25,50,75,100],xlim=(-.17,3.17))
    ax.set_title(["WikiText","LAMBADA"][p],fontsize=9.5,weight="bold",loc="left")
    ax.set_xlabel("Original clearance quartile",fontsize=8,labelpad=3)
    if p==0:
        ax.set_ylabel("Coverage (%)",fontsize=8)
    else:
        ax.set_yticklabels([])
ax=axs[-1]
ax.axvline(0,color="#243342",lw=.85,alpha=.75)
for i,src in enumerate(("wiki","lambada")):
    y = 1-i
    def wide(arm):
        return np.array([np.array(rows[f"{src}/{s}/{arm}"]["3"]["positive"])[:,1].mean()
                         for s in data["meta"]["seeds"]])
    d = (wide("template")-wide("plain"))*100
    ax.scatter(d,y+np.linspace(-.18,.18,len(d)),s=15,facecolors="white",edgecolors=teal,lw=1.0)
    ax.scatter(d.mean(),y,s=22,marker="D",facecolors=navy,edgecolors="white",lw=.5,zorder=5)
    ax.text(-58,y+.31,["WikiText","LAMBADA"][i],size=7.5,weight="bold",color=navy)
    print(src,np.round(d,2))
ax.set(xlim=(-60,62),xticks=[-50,-25,0,25,50],ylim=(-.35,1.62),yticks=[])
ax.set_title("Wider family by seed",fontsize=9.5,weight="bold",loc="left")
ax.set_xlabel("Template minus plain (pp)",fontsize=8,labelpad=3)
for i,a in enumerate(axs):
    for side in ("right","top","left"):
        a.spines[side].set_visible(False)
    a.spines["bottom"].set_color("#bcc8d1")
    a.set_axisbelow(True)
    a.grid(axis="y" if i<2 else "x",color="#dfe7eb",lw=.6)
    a.tick_params(length=0,pad=3,labelsize=7.3)
fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,fontsize=7.6,
           bbox_to_anchor=(.48,-.009))
fig.savefig("paper/joint.pdf",metadata={"CreationDate":None})
