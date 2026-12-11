from common import *
import re
from collections import Counter
code=root/'Regulatory-Codebook.csv'
assert digest(code)=='0532ef71399b55f1a3b0073a1080f07d2f1622fe1bf7f3b3132a9bac16329578'
v=pd.read_csv(code)
rows=[]; examples=[];counts=[]
for d in get('documents.csv').itertuples():
 for dim,g in v.groupby('dimension',sort=False):
  for tier in ['core','full']:
   terms={tuple(term.split()) for term in g.loc[(g.tier=='core')|(tier=='full'),'exact_expression']}
   base=dict(instrument=d.doc_id,dimension=dim,vocabulary=tier,language=d.analysis_language)
   if d.analysis_language!='en':
    rows.append(base);continue
   total=n=segs=0;freq=Counter();ss=lines(d.doc_id)
   for j,line in enumerate(ss):
    ts=re.findall('[a-z]+',line.lower());total+=len(ts);i=0;hits=[]
    while i<len(ts):
     found=next((tuple(ts[i:i+k]) for k in [4,3,2,1] if len(ts[i:i+k])==k and tuple(ts[i:i+k]) in terms),None)
     if found:
      hits.append(' '.join(found));i+=len(found)
     else:i+=1
    if hits:
     if segs==0:
      examples.append(dict(**base,line=j+1,matched=' | '.join(hits),wording=line,previous=ss[j-1] if j else '',following=ss[j+1] if j+1<len(ss) else ''))
     segs+=1;n+=len(hits);freq.update(hits)
   rows.append(dict(**base,tokens=total,mentions=n,per_1000=1000*n/total,lines_with_match=segs))
   counts.extend(dict(**base,term=k,count=value) for k,value in freq.items())
save(rows,'Lexical-Profiles');save(examples,'Lexical-Contexts');save(counts,'Term-Counts')
