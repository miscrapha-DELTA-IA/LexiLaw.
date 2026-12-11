from common import *
import re
z=pd.read_csv(root/'Lexical-Profiles.csv').dropna()
sens=[]
for dim,g in z.groupby('dimension'):
 q=g.pivot(index='instrument',columns='vocabulary',values='per_1000')
 sens.append(dict(dimension=dim,rank_agreement=q.corr(method='spearman').iloc[0,1],full_leader=q.full.idxmax(),core_leader=q.core.idxmax(),full_occurrences=g.query("vocabulary=='full'").mentions.sum(),core_occurrences=g.query("vocabulary=='core'").mentions.sum()))
save(sens,'Core-Sensitivity')
p=pd.read_csv(root/'Segment-Probabilities.csv')
rows=[]
for d,g in p.groupby('doc_id'):
 ss=lines(d);v=g[g.T1>=.5]
 rows.append(dict(instrument=d,eligible=len(g),T1_at_least_half=len(v),explicit_EU_European_or_Parliament=sum(bool(re.search(r'\b(eu|european|parliament)\b',ss[j-1],re.I)) for j in v.line)))
save(rows,'T1-Diagnostic')
pairs=get('pair_features.csv')
res=[]
for scope,g in [('English',pairs.dropna()),('Full',pairs)]:
 for m in ['tfidf','jaccard','sbert','centered']:
  if scope=='Full' and m in ['tfidf','jaccard']:continue
  h=g.copy();h['rank']=g[m].rank(ascending=False)
  for a,b in [('EU_2021','EU_2024'),('BR_2023','EU_2024'),('BR_2025','EU_2024'),('CN_2023','CN_2025'),('CA_2023','GB_2024')]:
   for _,row in h[(h.a==a)&(h.b==b)].iterrows():res.append(dict(scope=scope,pairs=len(g),metric=m,a=a,b=b,score=row[m],rank=row['rank']))
save(res,'Case-Scores')
