"""Recalculate descriptive contrasts from archived exports; no model dependencies."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
root = Path(__file__).resolve().parents[1]
files = {'corpus_integrity.csv': 'data/manifests/corpus_integrity.csv', 'derived_corpus_manifest.csv': 'data/manifests/derived_corpus_manifest.csv', 'expansion_metadata.csv': 'data/manifests/expansion_metadata.csv', 'jaccard_us_clean.csv': 'supplementary/jaccard_us_clean.csv', 'k5_topic_alignment.csv': 'results/topics_networks/k5_topic_alignment.csv', 'projection_aligned_delta.csv': 'results/topics_networks/projection_aligned_delta.csv', 'sbert_us_clean.csv': 'supplementary/sbert_us_clean.csv', 'tfidf_us_clean.csv': 'supplementary/tfidf_us_clean.csv', 'ORIGINAL/frozen_k5_new_countries_projection.csv': 'results/expansion/frozen_k5_new_countries_projection.csv', 'ORIGINAL/lda_document_topic_profiles.csv': 'results/topics_networks/ORIGINAL/lda_document_topic_profiles.csv', 'ORIGINAL/lda_final_topics.csv': 'results/topics_networks/ORIGINAL/lda_final_topics.csv', 'ORIGINAL/lda_selection_and_balancing.csv': 'results/historical/lda_selection_and_balancing.csv', 'ORIGINAL/lda_topic_bootstrap_stability.csv': 'results/topics_networks/ORIGINAL/lda_topic_bootstrap_stability.csv', 'ORIGINAL/lda_topic_bootstrap_summary.csv': 'results/topics_networks/ORIGINAL/lda_topic_bootstrap_summary.csv', 'ORIGINAL/louvain_network_sensitivity.csv': 'results/historical/louvain_network_sensitivity.csv', 'ORIGINAL/louvain_word_communities_main.csv': 'supplementary/louvain_word_communities_main.csv', 'US_CLEAN_ONLY/frozen_k5_new_countries_projection.csv': 'results/topics_networks/US_CLEAN_ONLY/frozen_k5_new_countries_projection.csv', 'US_CLEAN_ONLY/lda_document_topic_profiles.csv': 'results/topics_networks/US_CLEAN_ONLY/lda_document_topic_profiles.csv', 'US_CLEAN_ONLY/lda_final_topics.csv': 'results/topics_networks/US_CLEAN_ONLY/lda_final_topics.csv', 'US_CLEAN_ONLY/lda_selection_and_balancing.csv': 'supplementary/lda_selection_and_balancing.csv', 'US_CLEAN_ONLY/lda_topic_bootstrap_stability.csv': 'results/topics_networks/US_CLEAN_ONLY/lda_topic_bootstrap_stability.csv', 'US_CLEAN_ONLY/lda_topic_bootstrap_summary.csv': 'supplementary/lda_topic_bootstrap_summary.csv', 'US_CLEAN_ONLY/louvain_network_sensitivity.csv': 'supplementary/louvain_network_sensitivity.csv', 'US_CLEAN_ONLY/louvain_word_communities_main.csv': 'supplementary/louvain_word_communities_main.csv'}
def source(key):
    return root / files[key]
out = root/'build/descriptive'
out.mkdir(exist_ok=True, parents=True)
def save(df, name):
    df.to_csv(out/(name+'.csv'),index=False)
def read(stem):
    return pd.read_csv(source(stem+'.csv'))
metrics = ['tfidf','jaccard','sbert']
mat = {m:pd.read_csv(source(m+'_us_clean.csv'),index_col=0) for m in metrics}
docs = read('derived_corpus_manifest').set_index('doc_id')
meta = read('corpus_integrity').set_index('doc_id')
exp = read('expansion_metadata').set_index('doc_id')
docs['genre'] = pd.concat([exp.genre,pd.Series({'BR_2023':'legislative_bill','BR_2025':'senate_substitute_bill','EU_2021':'legislative_proposal','EU_2024':'adopted_regulation','US_2023':'executive_order','US_2025':'executive_orders_and_policy_plan'})])
docs['language'] = meta.analysis_language
for m,a in mat.items():
    assert set(a.index)==set(a.columns) and np.allclose(a,a.T.loc[a.index,a.columns])
rows=[]
for a,b in combinations(sorted(docs.index),2):
    row={'doc_a':a,'doc_b':b,'pair':a+' / '+b}
    for unit,col in [('words','derived_tokens'),('characters','derived_characters')]:
        row[unit] = min(docs.loc[a,col],docs.loc[b,col])
    for m,t in mat.items():
        row[m]=t.loc[a,b] if a in t.index and b in t.index else np.nan
    rows.append(row)
pairs=pd.DataFrame(rows)
common=pairs.dropna().copy()
assert len(common)==91 and len(pairs)==153
save(pairs,'pair_scores_length')
ranks=common.set_index('pair')[metrics].rank(ascending=False,method='average')
agreement=[]; discrepancies=[]; lengths=[]; outliers=[]
for a,b in combinations(metrics,2):
    rho=ranks[a].corr(ranks[b])
    agreement.append([a,b,len(common),rho])
    tab=ranks[[a,b]].copy().set_axis(['rank_a','rank_b'],axis=1)
    tab['absolute_gap']=(tab.rank_a-tab.rank_b).abs()
    discrepancies.append(tab.assign(metric_a=a,metric_b=b).reset_index().sort_values(['absolute_gap','pair'],ascending=[False,True]))
for m,scope in [('jaccard','English'),('tfidf','English'),('sbert','English'),('sbert','All')]:
    sample=common if scope=='English' else pairs
    for measure in ['words','characters']:
        ranked=sample.set_index('pair')[[measure,m]].rank(pct=True)
        gap=(ranked[m]-ranked[measure]).rename('score_minus_length_percentile')
        tab=sample.merge(gap,on='pair').assign(metric=m,scope=scope,length_measure=measure)
        outliers.append(tab)
        lengths.append([m,scope,measure,len(tab),ranked[measure].corr(ranked[m])])
save(pd.DataFrame(agreement,columns=['metric_a','metric_b','n','rho']),'agreement')
save(pd.concat(discrepancies),'rank_discrepancies')
save(pd.DataFrame(lengths,columns=['metric','scope','length_measure','n','rho']),'length_correlations')
save(pd.concat(outliers),'length_rank_discrepancies')
br=[]
for m,t in mat.items():
    for partner in t.index.difference(['BR_2023','BR_2025']):
        a,b=t.loc[['BR_2023','BR_2025'],partner]
        br.append([m,partner,a,b,b-a])
save(pd.DataFrame(br,columns=['metric','partner','BR_2023','BR_2025','delta']),'brazil')
topics=['T1','T2','T3','T4','T5']
mapping=read('k5_topic_alignment').set_index('original_topic').clean_topic
profiles=[]; selections=[]; nets=[]; boots=[]; memberships=[]
for sc in ['ORIGINAL','US_CLEAN_ONLY']:
    hist=pd.read_csv(source(sc+'/lda_document_topic_profiles.csv')).pivot(index='doc_id',columns='topic',values='length_weighted_probability')
    proj=pd.read_csv(source(sc+'/frozen_k5_new_countries_projection.csv')).set_index('doc_id')[topics]
    for kind,df in [('Historical fit',hist),('Frozen projection',proj)]:
        assert np.allclose(df.sum(axis=1),1,atol=1e-5)
        profiles.append(df.assign(scenario=sc,kind=kind,genre=docs.genre,dominant=df.idxmax(axis=1)).reset_index())
    sel=pd.read_csv(source(sc+'/lda_selection_and_balancing.csv'))
    for cond,g in sel.groupby('condition'):
        best=g.loc[g.validation_perplexity.idxmin()]
        coh=g.loc[g.cv_coherence.idxmax()]
        selections.append([sc,cond,best.K,best.validation_perplexity,best.heldout_test_perplexity,coh.K,coh.cv_coherence])
    nets.append(pd.read_csv(source(sc+'/louvain_network_sensitivity.csv')).assign(scenario=sc))
    boots.append(pd.read_csv(source(sc+'/lda_topic_bootstrap_summary.csv')).assign(scenario=sc))
    memberships.append(pd.read_csv(source(sc+'/louvain_word_communities_main.csv')).assign(scenario=sc))
allprof=pd.concat(profiles)
save(allprof,'genre_profiles')
save(pd.DataFrame(selections,columns=['scenario','condition','best_K_perplexity','validation_perplexity','test_perplexity','best_K_coherence','max_coherence']),'selection')
save(pd.concat(boots),'bootstrap')
p=allprof[allprof.kind=='Frozen projection'].set_index('doc_id')
orig=p[p.scenario=='ORIGINAL'][topics]
clean=p[p.scenario=='US_CLEAN_ONLY'][mapping.tolist()].set_axis(topics,axis=1)
delta=clean-orig
assert np.allclose(delta,read('projection_aligned_delta').set_index('doc_id').loc[delta.index,topics])
save(delta.reset_index(),'aligned_projection_delta')
save(delta.agg(['mean','min','max']).T.assign(decreased=(delta<0).sum(),increased=(delta>0).sum()).rename_axis('original_topic').reset_index(),'projection_shift_summary')
net=pd.concat(nets)
save(net,'network_settings')
memb=pd.concat(memberships)
save(memb,'community_membership')
g=memb[(memb.community>=0)&(memb.scenario=='US_CLEAN_ONLY')].sort_values(['doc_id','community','weighted_degree','term'],ascending=[True,True,False,True])
save(g.groupby(['doc_id','community']).agg(terms=('term',', '.join),active_terms=('term','size')).reset_index(),'community_groups')
comp=[]
for (sc,cond),v in net.groupby(['scenario','condition']):
    v=v.set_index('doc_id')
    for a,b in [('BR_2023','BR_2025'),('EU_2021','EU_2024'),('US_2023','US_2025')]:
        d=v.loc[b,['modularity','density','isolated_nodes','communities']]-v.loc[a,['modularity','density','isolated_nodes','communities']]
        comp.append(dict(scenario=sc,condition=cond,earlier=a,later=b,**d.to_dict()))
save(pd.DataFrame(comp),'network_temporal_deltas')
