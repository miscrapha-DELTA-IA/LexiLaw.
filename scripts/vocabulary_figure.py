from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
inputs=root/'configs'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from figure_fonts import register_fonts
register_fonts()
from matplotlib.colors import LinearSegmentedColormap
plt.style.use(inputs/'lexilaw.mplstyle')
z=pd.read_csv(root/'supplementary/Lexical-Profiles.csv').query("language=='en'")
order=['Risk and Safety','Rights and Data Protection','Accountability and Oversight','Transparency and Disclosure','Innovation and Development','Human Agency']
labels=['Risk','Rights','Oversight','Disclosure','Innovation','Agency']
fig,axes=plt.subplots(1,2,figsize=(138/25.4,4.2),layout='constrained',sharey=True)
cm=LinearSegmentedColormap.from_list('LexiLaw',['#F5F3F9','#C5BADD','#8A79B6','#55468A','#34265D'])
for ax,tier,title in zip(axes,['full','core'],['A   Full vocabulary','B   Core vocabulary']):
 table=z.query('vocabulary==@tier').pivot(index='instrument',columns='dimension',values='per_1000')[order]
 im=ax.imshow(table,aspect='auto',cmap=cm,vmin=0,vmax=z.per_1000.max(),interpolation='nearest')
 ax.set_xticks(range(6),labels,rotation=58,ha='right');ax.set_yticks(range(len(table)),table.index.str.replace('_',' '))
 ax.set_title(title,loc='left');ax.tick_params(length=0,pad=3)
cb=fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.76,aspect=34,pad=.025)
cb.set_label('Vocabulary matches per 1,000 English tokens')
folder=root/'build/figures';folder.mkdir(exist_ok=True, parents=True)
for ext in ['png','svg','pdf']:
 # Use vector cells in vector outputs.
 if ext=='svg':
  for ax in axes:
   img=ax.images[0];a=img.get_array();img.remove()
   ax.pcolormesh(__import__('numpy').arange(7)-.5,__import__('numpy').arange(len(a)+1)-.5,a,cmap=cm,vmin=0,vmax=z.per_1000.max(),linewidth=0)
  cb.solids.set_rasterized(False)
 fig.savefig(folder/('regulatory-vocabulary.'+ext),dpi=600)
