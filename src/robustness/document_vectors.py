"""Descriptive analysis of archived document vectors, audit logs and matrices."""
from itertools import combinations, product
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import os
root=Path(os.environ['LEXILAW_CONTROLLED_RUN']).resolve()
src=root/'inputs'; out=root/'data';out.mkdir(exist_ok=True)
for row in pd.read_csv(root/'manifests/inputs.csv').itertuples():
    assert hashlib.sha256((src/row.file).read_bytes()).hexdigest()==row.sha256
def read(name):return pd.read_csv(src/(name+'.csv'))
def save(df,name):df.to_csv(out/(name+'.csv'),index=False)
def rho(a,b):return np.corrcoef(rankdata(a),rankdata(b))[0,1]
docs=read('derived_corpus_manifest').set_index('doc_id').sort_index()
meta=read('corpus_integrity').set_index('doc_id')
docs=docs.join(meta[['analysis_language','source_language','english_lexical_eligible']])
docs['genre']=read('genre_profiles').drop_duplicates('doc_id').set_index('doc_id').genre.combine_first(read('expansion_metadata').set_index('doc_id').genre)
assert not docs.genre.isna().any()
chunks=read('original_embedding_chunk_audit')
new=read('clean_us2025_chunk_audit');assert set(new.doc_id)=={'US_2025'}
chunks=pd.concat([chunks[chunks.doc_id!='US_2025'],new]).sort_values(['doc_id','chunk_no'])
assert set(chunks.doc_id)==set(docs.index)
for key,g in chunks.groupby('doc_id'):
    assert np.array_equal(g.chunk_no,np.arange(len(g))) and (g.tokens<=g.max_seq).all() and (g.weight>0).all()
docs['chunks']=chunks.groupby('doc_id').size()
docs['model_token_weight']=chunks.groupby('doc_id').weight.sum()
save(docs.reset_index(),'documents')
ids=docs.index.to_list(); english=docs.index[docs.english_lexical_eligible].to_list()
assert len(ids)==18 and len(english)==14
def matrix(name):
    d=read(name).set_index('Unnamed: 0').sort_index()
    d=d.loc[d.index,d.index];assert np.allclose(d,d.T,atol=1e-6) and np.allclose(np.diag(d),1,atol=1e-6)
    return d
mats={m:matrix(m+'_us_clean') for m in ['tfidf','jaccard','sbert']}
assert all(list(mats[m].index)==english for m in ['tfidf','jaccard']) and list(mats['sbert'].index)==ids
def cosine(v):
    norms=np.linalg.norm(v,axis=1);assert np.all(norms>0)
    v=v/norms[:,None];return v@v.T
v=np.stack([np.load(src/f'embedding_original_{k}.npy',allow_pickle=False) for k in ids])
assert v.shape==(18,384) and np.isfinite(v).all()
errors=[]
for scenario in ['original','us_clean']:
    if scenario=='us_clean':v[ids.index('US_2025')]=np.load(src/'embedding_clean_US_2025.npy',allow_pickle=False)
    diff=cosine(v)-matrix('sbert_'+scenario).values
    errors.append([scenario,abs(diff).max(),np.sqrt(np.mean(diff**2))])
    assert abs(diff).max()<1e-6
save(pd.DataFrame(errors,columns=['scenario','max_abs_error','rmse']),'vector_reproduction')
center=v.mean(axis=0)
centered=cosine(v-center)
mats['centered']=pd.DataFrame(centered,index=ids,columns=ids)
mats['centered'].rename_axis('doc_id').to_csv(out/'sbert_centered_matrix.csv')
pairs=[]
for a,b in combinations(ids,2):
    lang_a,lang_b=docs.loc[[a,b],'analysis_language']
    row=dict(a=a,b=b,pair=a+' / '+b,language_pair='–'.join(sorted([lang_a,lang_b])),same_language=lang_a==lang_b)
    for key,field in [('char','derived_characters'),('space','derived_tokens'),('chunks','chunks')]:
        lo,hi=sorted(docs.loc[[a,b],field])
        row.update({key+'_min':lo,key+'_max':hi,key+'_ratio':lo/hi})
    for m,t in mats.items():row[m]=t.loc[a,b] if a in t.index and b in t.index else np.nan
    pairs.append(row)
allpairs=pd.DataFrame(pairs)
common=allpairs.dropna()
save(allpairs,'pair_features')
settings=[('English',common,english),('Full',allpairs,ids)]
def comparisons(scope):
    within=[('tfidf','jaccard'),('sbert','tfidf'),('sbert','jaccard')] if scope=='English' else []
    metrics=['tfidf','jaccard','sbert','centered'] if scope=='English' else ['sbert','centered']
    return within+[(u+'_min',m) for u in ['char','space'] for m in metrics]+[('sbert','centered')]
loo=[];adjusted=[];chunk_assoc=[];perm=[];strata=[];movement=[]
rng=np.random.default_rng(34520610)
for scope,d,units in settings:
    n=len(units)
    for a,b in comparisons(scope):
        full=rho(d[a],d[b])
        for doc in units:
            kept=d[(d.a!=doc)&(d.b!=doc)]
            r=rho(kept[a],kept[b])
            loo.append([scope,a,b,doc,len(kept),full,r,r-full])
    if scope=='English':
        for a,b in [('tfidf','jaccard'),('sbert','tfidf'),('sbert','jaccard')]:
            y=np.column_stack([rankdata(d[a]),rankdata(d[b])])
            for u in ['char','space']:
                for spec in [('min',),('max',),('ratio',),('min','max'),('min','max','ratio')]:
                    X=np.column_stack([np.ones(len(d))]+[rankdata(d[u+'_'+k]) for k in spec])
                    beta,_,rank,_=np.linalg.lstsq(X,y,rcond=None)
                    res=y-X@beta
                    adjusted.append([a,b,u,'+'.join(spec),len(d),rank,rho(d[a],d[b]),np.corrcoef(res.T)[0,1]])
    for sub,g in [('all',d)]+list(d.groupby('language_pair'))+list(d.groupby('same_language')):
        strata.append([scope,sub,len(g),g.sbert.mean(),g.centered.mean(),g.sbert.median(),g.centered.median(),rho(g.sbert,g.centered) if len(g)>2 else np.nan])
    for stat in ['min','max','ratio']:
        for m in ['sbert','centered','char_'+stat,'space_'+stat]:
            chunk_assoc.append([scope,stat,m,len(d),rho(d['chunks_'+stat],d[m])])
    old=d.sbert.rank(ascending=False);after=d.centered.rank(ascending=False)
    movement.append(d[['a','b','pair','same_language','sbert','centered']].assign(scope=scope,original_rank=old,centered_rank=after,rank_change=after-old))
    # Fixed order of upper triangle matches combinations(sorted document IDs, 2).
    i,j=np.triu_indices(n,1)
    assert list(zip(d.a,d.b))==[(units[p],units[q]) for p,q in zip(i,j)]
    free=np.stack([rng.permutation(n) for _ in range(9999)])
    groups={}
    for k,doc in enumerate(units):groups.setdefault(doc.split('_')[0],[]).append(k)
    paired=[g for g in groups.values() if len(g)==2]
    assert max(map(len,groups.values()))==2
    restricted=[]
    for flags in product([0,1],repeat=len(paired)):
        order=np.arange(n)
        for swap,(x,z) in zip(flags,paired):
            if swap:order[[x,z]]=order[[z,x]]
        restricted.append(order)
    for a,b in comparisons(scope):
        if 'centered' in (a,b) or a=='space_min':continue
        left=rankdata(d[a]);left-=left.mean()
        right=rankdata(d[b]);right-=right.mean()
        sq=np.zeros((n,n));sq[i,j]=right;sq[j,i]=right
        denom=np.linalg.norm(left)*np.linalg.norm(right)
        obs=np.dot(left,right)/denom
        for design,orders in [('unrestricted',free),('within_jurisdiction',np.array(restricted))]:
            null=np.sum(sq[orders[:,i],orders[:,j]]*left,axis=1)/denom
            hits=(abs(null)>=abs(obs)-1e-12).sum();mc=int(design=='unrestricted')
            perm.append([scope,a,b,design,len(null),obs,hits,(hits+mc)/(len(null)+mc),np.median(null),null.min(),null.max()])
loo=pd.DataFrame(loo,columns=['scope','x','y','excluded','remaining_pairs','full_rho','loo_rho','change'])
save(loo,'leave_one_out')
summary=loo.groupby(['scope','x','y']).agg(full=('full_rho','first'),minimum=('loo_rho','min'),median=('loo_rho','median'),maximum=('loo_rho','max')).reset_index()
top=loo.loc[loo.change.abs().groupby([loo.scope,loo.x,loo.y]).idxmax(),['scope','x','y','excluded','change']]
save(summary.merge(top),'leave_one_out_summary')
save(pd.DataFrame(adjusted,columns=['x','y','unit','controls','n','design_rank','unadjusted','partial_rho']),'partial_ranks')
save(pd.DataFrame(perm,columns=['scope','x','y','design','permutations','rho','extreme','conditional_tail','null_median','null_min','null_max']),'document_permutations')
save(pd.DataFrame(chunk_assoc,columns=['scope','chunk_stat','comparison','pairs','rho']),'chunk_associations')
save(pd.DataFrame(strata,columns=['scope','stratum','n','mean_original','mean_centered','median_original','median_centered','rank_agreement']),'language_strata')
save(pd.concat(movement),'pair_rank_changes')
docassoc=[]
for scope,_,units in settings:
    for prop in ['derived_characters','derived_tokens']:
        docassoc.append([scope,len(units),prop,rho(docs.loc[units,'chunks'],docs.loc[units,prop])])
save(pd.DataFrame(docassoc,columns=['scope','n','property','rho_with_chunks']),'document_chunk_length')
br=[];brlength=[]
for m,t in mats.items():
    partners=t.index.difference(['BR_2023','BR_2025'])
    diff=t.loc['BR_2025',partners]-t.loc['BR_2023',partners]
    df=pd.DataFrame({'metric':m,'partner':partners,'earlier':t.loc['BR_2023',partners].values,'later':t.loc['BR_2025',partners].values,'gain':diff.values,'gain_rank':diff.rank(ascending=False).values})
    for field in ['derived_characters','derived_tokens']:
        lens=docs.loc[partners,field].to_numpy()
        delta=np.minimum(lens,docs.loc['BR_2025',field])-np.minimum(lens,docs.loc['BR_2023',field])
        df[field]=lens;df['change_min_'+field]=delta
        for var in [field,'change_min_'+field]:brlength.append([m,var,len(df),rho(df[var],df.gain)])
    br.append(df)
save(pd.concat(br),'brazil_partner_ranks')
save(pd.DataFrame(brlength,columns=['metric','variable','n','rho_with_gain']),'brazil_length')
