"""Render archived numerical results; no model fitting or data modification."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from figure_fonts import register_fonts
register_fonts()
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter, NullFormatter
R=Path(__file__).resolve().parents[1]
O=R/'build/figures'; O.mkdir(exist_ok=True,parents=True)
plt.style.use(R/'configs/lexilaw.mplstyle')
PDF_MATH = {'mathtext.fontset':'custom','mathtext.bf':'Liberation Sans:bold','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic','mathtext.default':'regular'}
I='#55468A'; T='#277D7A'; A='#BC873B'; G='#8793A2'; TEXT='#252B35'; GRID='#E2E5EA'; LIGHT='#F1EEF6'
plt.rcParams.update({'text.color':TEXT,'axes.labelcolor':TEXT,'axes.edgecolor':TEXT,'xtick.color':TEXT,'ytick.color':TEXT,'grid.color':GRID,'font.sans-serif':['Liberation Sans','Arial','DejaVu Sans']})
N={'tfidf':'TF-IDF','jaccard':'Jaccard','sbert':'SBERT'}
W=138/25.4
seq=LinearSegmentedColormap.from_list('lexilaw_seq',['#F5F3F9','#C5BADD','#8A79B6',I,'#34265D'])
div=LinearSegmentedColormap.from_list('lexilaw_delta',['#925A1C','#DDBB83','#F7F6F3','#A4D0CA','#176662'])
DATA = {'agreement': 'results/descriptive/agreement.csv', 'aligned_projection_delta': 'results/topics_networks/projection_aligned_delta.csv', 'brazil': 'results/descriptive/brazil.csv', 'length_correlations': 'results/descriptive/length_correlations.csv', 'length_rank_discrepancies': 'results/descriptive/length_rank_discrepancies.csv', 'network_temporal_deltas': 'results/descriptive/network_temporal_deltas.csv', 'pair_scores_length': 'results/descriptive/pair_scores_length.csv', 'rank_discrepancies': 'results/descriptive/rank_discrepancies.csv'}
def data(n):return pd.read_csv(R / DATA[n])
def fmt_id(s):return s.replace('_20','')
def pair_id(s):return fmt_id(s).replace(' / ','–')
def save(f,n):
    # Fixed 138 mm width; no automatic cropping that would change physical font size.
    for ext in ('pdf','svg','png'):
        with matplotlib.rc_context(PDF_MATH if ext == 'pdf' else {}):
            f.savefig(O/f'{n}.{ext}',dpi=600)
    plt.close(f)
def panel(ax,l,title=None):
    ax.set_title((f'{l}   {title}' if title else l),loc='left',pad=7,fontweight='bold' if not title else 'normal')
    # separate bold panel letter via mathtext, same text font
    ax.set_title(r'$\bf{'+l+'}$'+('   '+title if title else ''),loc='left',pad=7)
def grid(ax,axis='y'):ax.grid(axis=axis,zorder=0,color=GRID);ax.set_axisbelow(True)
def dots(ax,x,y):ax.scatter(x,y,s=12,c=I,alpha=.62,linewidths=0,zorder=3)
def highlight(ax,x,y):ax.scatter([x],[y],s=29,marker='D',facecolor='white',edgecolor=A,linewidth=1.15,zorder=5)
def annot(ax,x,y,label,offset,ha='left'):
    ax.annotate(label,(x,y),xytext=offset,textcoords='offset points',ha=ha,va='center',fontsize=8,color=TEXT,arrowprops={'arrowstyle':'-','color':G,'lw':.65,'shrinkA':2,'shrinkB':4},zorder=6,bbox={'facecolor':'white','edgecolor':'none','pad':.6})
# Agreement: three panels with same physical width and selective annotation.
p=data('pair_scores_length').dropna().set_index('pair'); dis=data('rank_discrepancies')
f,axs=plt.subplots(1,3,figsize=(W,2.55),layout='constrained');f.get_layout_engine().set(w_pad=.065,h_pad=.065,wspace=.035)
for i,(ax,r) in enumerate(zip(axs,data('agreement').itertuples())):
    a,b=r.metric_a,r.metric_b; dots(ax,p[a],p[b]);grid(ax)
    d=dis.query('metric_a==@a and metric_b==@b'); ids=d.loc[d.absolute_gap==d.absolute_gap.max(),'pair'].tolist()
    for j,key in enumerate(ids):
        x,y=p.loc[key,[a,b]];highlight(ax,x,y)
        # place annotations directly adjacent, separated by leaders
        offset=[(13, -13),(13,16)][j%2] if i==1 else ((11,-14) if i==0 else (13,-13))
        annot(ax,x,y,pair_id(key),offset)
    panel(ax,chr(65+i),f'ρ = {r.rho:.3f}');ax.set_xlabel(N[a]+' similarity');ax.set_ylabel(N[b]+' similarity')
    ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(4));ax.margins(x=.11,y=.13)
save(f,'01-agreement')
# Length: characters main; whitespace supplemental, exactly same observations.
for unit,filename in [('characters','02-length'),('words','S3-length-whitespace')]:
    f,axs=plt.subplots(2,2,figsize=(W,4.45),layout='constrained');f.get_layout_engine().set(w_pad=.09,h_pad=.09,wspace=.07,hspace=.08)
    dd=data('length_rank_discrepancies'); corr=data('length_correlations').query('length_measure==@unit')
    for i,(ax,r) in enumerate(zip(axs.flat,corr.itertuples())):
        m=r.metric; d=dd.query('metric==@m and scope==@r.scope and length_measure==@unit');dots(ax,d[unit],d[m]);grid(ax)
        z=d.loc[d.score_minus_length_percentile.abs().idxmax()];highlight(ax,z[unit],z[m]);ax.set_xscale('log');ax.margins(x=.09,y=.1)
        offset=(10,-11) if i!=3 else (-8,17);annot(ax,z[unit],z[m],pair_id(z['pair']),offset,ha='right' if i==3 else 'left')
        panel(ax,chr(65+i),f'{N[m]} ({r.n} pairs)');ax.text(.97,.05,f'ρ = {r.rho:.3f}',ha='right',va='bottom',transform=ax.transAxes,fontsize=9,bbox=dict(facecolor='white',edgecolor='none',pad=1))
        ax.set_ylabel('Similarity');ax.set_xlabel('Shorter document (characters)' if unit=='characters' else 'Shorter document (whitespace units)')
        ticks=[v for v in ([100,300,1000,3000,10000,30000,100000] if unit=='words' else [1000,3000,10000,30000,100000,300000]) if d[unit].min()*.8<=v<=d[unit].max()*1.3]; ax.set_xticks(ticks,[f'{v//1000}k' if v>=1000 else str(v) for v in ticks]);ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_major_locator(MaxNLocator(4))
    save(f,filename)
# Brazil: shared partner order; show explicit NA, independent scales.
br=data('brazil');partners=sorted(br.partner.unique());f,axs=plt.subplots(1,3,figsize=(W,4.25),sharey=True,layout='constrained');f.get_layout_engine().set(w_pad=.07,h_pad=.07,wspace=.05)
for i,(ax,m) in enumerate(zip(axs,['tfidf','jaccard','sbert'])):
    q=br.query('metric==@m').set_index('partner');ax.axvline(0,color=G,lw=.85,zorder=1);grid(ax,'x')
    for j,k in enumerate(partners):
        if k not in q.index:
            ax.text(.97,j,'NA',ha='right',va='center',fontsize=7,color=G,transform=ax.get_yaxis_transform());continue
        v=q.loc[k,'delta'];c=A if k.startswith('EU_') else I;ax.hlines(j,min(0,v),max(0,v),color=c,lw=1.05,zorder=2);ax.scatter(v,j,s=23,marker='D' if k.startswith('EU_') else 'o',color=c,zorder=3)
    panel(ax,chr(65+i),N[m]);ax.set_xlabel('Δ similarity');ax.set_yticks(range(len(partners)),[fmt_id(k) for k in partners]);ax.xaxis.set_major_locator(MaxNLocator(3));ax.margins(x=.13,y=.045);ax.tick_params(axis='y',length=0)
axs[0].invert_yaxis();f.legend(handles=[Line2D([],[],marker='o',color=I,label='Other instruments',lw=1),Line2D([],[],marker='D',color=A,label='EU instruments',lw=1)],loc='outside lower center',ncol=2,frameon=False)
save(f,'03-brazil')
# Heatmaps: contrast chosen from actual cell luminance, fixed physical type.
def lum_color(c):
    rgb=np.array(c[:3]);rgb=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);return 'white' if np.dot(rgb,[.2126,.7152,.0722])<.36 else TEXT
def heat(ax,d,cmap,norm,formatting,fontsize=8.5):
    im=ax.imshow(d.values,cmap=cmap,norm=norm,aspect='auto',interpolation='none'); ax.set_xticks(range(d.shape[1]),d.columns);ax.set_yticks(range(d.shape[0]),[fmt_id(k) for k in d.index]);ax.tick_params(length=0)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_xticks(np.arange(-.5,d.shape[1],1),minor=True);ax.set_yticks(np.arange(-.5,d.shape[0],1),minor=True);ax.grid(which='minor',color='white',linewidth=.8);ax.tick_params(which='minor',length=0)
    for (y,x),v in np.ndenumerate(d.values):ax.text(x,y,formatting(v),ha='center',va='center',fontsize=fontsize,color=lum_color(cmap(norm(v))))
    return im
# Aligned topic shifts. Row and column identities explicit.
d=data('aligned_projection_delta').set_index('doc_id')*100; align=pd.read_csv(R/'results/topics_networks/k5_topic_alignment.csv').set_index('original_topic');d.columns=[f'{k} → {align.loc[k,"clean_topic"]}' for k in d.columns]
f,ax=plt.subplots(figsize=(W,3.0),layout='constrained');norm=Normalize(-26,26);im=heat(ax,d,div,norm,lambda v:f'{v:+.2f}' if abs(v)<.05 else f'{v:+.1f}');ax.xaxis.tick_top();ax.set_xlabel('Original topic → corrected topic',labelpad=8);ax.xaxis.set_label_position('top');cb=f.colorbar(im,ax=ax,shrink=.88,pad=.04,ticks=[-20,-10,0,10,20]);cb.set_label('Change (percentage points)');save(f,'04-aligned-projections')
# Network parameter sensitivity: identical marker and color mapping across panels.
n=data('network_temporal_deltas').query("scenario=='US_CLEAN_ONLY'");conds=['main','window5','threshold_low','threshold_high'];f,axs=plt.subplots(1,3,figsize=(W,2.5),layout='constrained');f.get_layout_engine().set(w_pad=.07,h_pad=.07,wspace=.055)
for i,(ax,field,label) in enumerate(zip(axs,['modularity','density','isolated_nodes'],['Δ modularity','Δ density','Δ isolates'])):
    ax.axvline(0,lw=.85,color=G);grid(ax,'x')
    for j,(code,mark,c) in enumerate([('BR','o',I),('EU','D',A),('US','^',T)]):
        q=n[n.earlier.str.startswith(code)].set_index('condition').loc[conds];ax.scatter(q[field],np.arange(4)+(j-1)*.15,marker=mark,s=27,color=c,label=code,zorder=3)
    panel(ax,chr(65+i));ax.set_xlabel(label);ax.xaxis.set_major_locator(MaxNLocator(3,integer=field=='isolated_nodes'));ax.set_yticks(range(4),['Main','Window 5','Lower cutoff','Higher cutoff'] if i==0 else ['']*4);ax.tick_params(axis='y',length=0);ax.set_ylim(3.5,-.5);ax.margins(x=.12)
f.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False);save(f,'05-network-settings')
# Existing Figure 2, re-rendered from corrected archived topic probabilities.
a=pd.read_csv(R/'results/topics_networks/US_CLEAN_ONLY/lda_document_topic_profiles.csv').pivot(index='doc_id',columns='topic',values='length_weighted_probability')*100
b=pd.read_csv(R/'results/topics_networks/US_CLEAN_ONLY/frozen_k5_new_countries_projection.csv').set_index('doc_id')[list(a.columns)]*100
f,axs=plt.subplots(2,1,figsize=(W,4.9),height_ratios=[6,8],layout='constrained');norm=Normalize(0,100)
for i,(ax,d) in enumerate(zip(axs,[a,b])):
    im=heat(ax,d,seq,norm,lambda v:f'{v:.1f}');ax.xaxis.tick_top();panel(ax,chr(65+i),'Historical fit' if i==0 else 'Frozen projections')
f.colorbar(im,ax=axs,label='Topic share (%)',shrink=.86,pad=.045,ticks=[0,25,50,75,100]);save(f,'06-topic-profiles')
# Existing similarity matrices: retain common theoretical scale and mark missing diagonal.
f,axs=plt.subplots(2,2,figsize=(W,5.65),layout='constrained');f.get_layout_engine().set(w_pad=.065,h_pad=.075,wspace=.055,hspace=.045)
for i,(ax,m,fn) in enumerate(zip(axs.flat,['SBERT','TF-IDF','Jaccard','Dice'],['sbert_us_clean','tfidf_us_clean','jaccard_us_clean','dice_lemma_concept_full'])):
    d=pd.read_csv(R/'supplementary'/f'{fn}.csv',index_col=0); arr=d.values.copy();np.fill_diagonal(arr,np.nan);cm=seq.copy();cm.set_bad('white');im=ax.imshow(arr,cmap=cm,vmin=0,vmax=1,aspect='equal',interpolation='none');ax.set_xticks(range(len(d)),[fmt_id(x) for x in d.columns],rotation=90,fontsize=7.5);ax.set_yticks(range(len(d)),[fmt_id(x) for x in d.index],fontsize=7.5);ax.tick_params(length=0,pad=2);panel(ax,chr(65+i),f'{m} ({len(d)} units)');
    for s in ax.spines.values():s.set_visible(False)
    ax.set_xticks(np.arange(-.5,len(d),1),minor=True);ax.set_yticks(np.arange(-.5,len(d),1),minor=True);ax.tick_params(which='minor',length=0);ax.grid(which='minor',color='white',linewidth=.23)
f.colorbar(im,ax=axs,label='Similarity',shrink=.6,pad=.035,ticks=[0,.25,.5,.75,1]);save(f,'S1-similarity-matrices')
