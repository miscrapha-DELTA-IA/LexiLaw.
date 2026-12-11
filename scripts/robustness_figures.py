"""Render document influence and embedding centering from the distributed CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_fonts import register_fonts
register_fonts()
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
plt.style.use(root / "configs/lexilaw.mplstyle")
purple, teal, amber, grey = "#55468A", "#277D7A", "#BC873B", "#8793A2"
ink = "#252B35"
plt.rcParams.update({k: ink for k in ["text.color","axes.labelcolor","axes.edgecolor","xtick.color","ytick.color"]})
plt.rcParams.update({"grid.color":"#E2E5EA","svg.hashsalt":"LexiLaw-V6-A"})
out = root / "build/figures"
out.mkdir(exist_ok=True, parents=True)
width = 138/25.4

def read(name):
    return pd.read_csv(root / "supplementary" / (name + ".csv"))

def save(fig, name):
    for ext in ["pdf","svg","png"]:
        fig.savefig(out / (name + "." + ext), dpi=600)
    plt.close(fig)

names = {"tfidf":"TF-IDF","jaccard":"Jaccard","sbert":"SBERT","centered":"Centered SBERT"}
fig, ax = plt.subplots(figsize=(width,3.5), layout="constrained")
summary = read("leave_one_out_summary")
rows = summary[(summary.x=="char_min") | ((summary.scope=="English") & summary.x.isin(["tfidf","sbert"]) & (summary.y!="centered"))].copy()
rows["label"] = [("Min. length / " + names[y] + (" (18)" if scope=="Full" else " (14)")) if x=="char_min" else names[x]+" / "+names[y]+" (14)" for scope,x,y in rows[["scope","x","y"]].itertuples(index=False,name=None)]
rows = rows.sort_values("full")
pos = np.arange(len(rows))
ax.hlines(pos,rows.minimum,rows.maximum,color=teal,lw=2,label="Deletion range")
ax.scatter(rows.full,pos,color=purple,s=20,zorder=3,label="Full set")
ax.set_yticks(pos,rows.label); ax.set_xlim(0,1)
ax.grid(axis="x"); ax.set_axisbelow(True)
ax.set_xlabel("Spearman correlation"); ax.legend(loc="lower right",frameon=False)
save(fig,"01-document-influence")

p=read("pair_rank_changes").query("scope=='Full'")
fig,ax=plt.subplots(figsize=(width,3.35),layout="constrained")
ax.plot([1,153],[1,153],color=grey,lw=.9,ls="--",zorder=0)
for same,color,title,marker in [(True,purple,"Same language","o"),(False,teal,"Different languages","^")]:
    u=p[p.same_language==same]; ax.scatter(u.original_rank,u.centered_rank,color=color,s=13,alpha=.72,marker=marker,label=title)
for key,offset in [("CN_2023 / CN_2025",(-7,-2)),("CL_2024 / CN_2025",(-9,6))]:
    r=p[p.pair==key].iloc[0]
    ax.annotate(key.replace("_20",""),(r.original_rank,r.centered_rank),xytext=offset,textcoords="offset points",ha="right",fontsize=8,bbox=dict(facecolor="white",edgecolor="none",pad=.4))
ax.set_xlabel("Original SBERT rank"); ax.set_ylabel("Centered SBERT rank")
ax.set_xticks([1,40,80,120,153]); ax.set_yticks([1,40,80,120,153])
ax.legend(loc="upper left",frameon=False); save(fig,"03-centering")
