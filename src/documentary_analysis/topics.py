from common import *
from normalization import CONCEPT_MAP, PROTECTED, CUSTOM_STRUCTURAL
import numpy as np
import re,joblib,spacy
from scipy.stats import rankdata
cv=joblib.load(inputs/'models/vectorizer_lda_k5_lemma_final.joblib')
lda=joblib.load(inputs/'models/lda_k5_lemma_final.joblib')
words=cv.get_feature_names_out()
c=lda.components_
phi=c/c.sum(1,keepdims=True)
exclusive=phi/phi.sum(0)
lift=phi/(c.sum(0)/c.sum())
termrows=[]
for t in range(5):
 f1=rankdata(phi[t],method='max')/len(words)
 f2=rankdata(exclusive[t],method='max')/len(words)
 for name,arr in [('probability',phi[t]),('exclusivity',exclusive[t]),('FREX',2/(1/f1+1/f2)),('lift',lift[t])]:
  for rank,i in enumerate(np.lexsort((words,-arr))[:15],1):
   termrows.append(dict(topic=f'T{t+1}',ranking=name,rank=rank,term=words[i],score=arr[i]))
save(termrows,'Topic-Terms')
nlp=spacy.load("en_core_web_sm",disable=["parser","ner"])
assert nlp.meta["version"]=="3.8.0"
stop=(set(nlp.Defaults.stop_words)|CUSTOM_STRUCTURAL)-PROTECTED
historical=get('lda_document_topic_profiles.csv')
fixed=get('frozen_k5_new_countries_projection.csv').set_index('doc_id')
diagnostics=get('segmentation_preprocessing_diagnostics.csv')
def process(s):
 s=s.lower()
 for pattern,repl in CONCEPT_MAP:s=re.sub(pattern,repl,s)
 return s
rows=[];samples=[];validation=[]
for d in get('documents.csv').query("analysis_language=='en'").doc_id:
 ss=lines(d); ix=[i for i,l in enumerate(ss) if len(re.findall('[a-zA-Z_]{2,}',l.lower()))>=6]
 if d in set(historical.doc_id):ix=[i for i in ix if len(ss[i].strip())>10]
 ix2=[];lem=[];weights=[]
 for i,doc in zip(ix,nlp.pipe((process(ss[i]) for i in ix),batch_size=96)):
  tokens=[]
  for item in doc:
   orig=item.text.lower()
   l=orig if '_' in orig and re.fullmatch('[a-z_]{2,}',orig) else (item.lemma_ or orig).lower()
   if re.fullmatch('[a-z_]{2,}',l) and l not in stop and orig not in stop:tokens.append(l)
  if len(tokens)>=6:ix2.append(i);lem.append(' '.join(tokens));weights.append(len(tokens))
 x=cv.transform(lem);probs=lda.transform(x);mass=np.asarray(x.sum(axis=1)).ravel()
 hist=d in set(historical.doc_id)
 if hist:
  audit=diagnostics.query('doc_id==@d and eligible_lda')
  assert list(audit.line_no)==[i+1 for i in ix2] and list(audit.lemma_token_count)==weights
  expected=historical.query('doc_id==@d').sort_values('topic').length_weighted_probability.to_numpy()
 else:expected=fixed.loc[d,[f'T{i}' for i in range(1,6)]].to_numpy(dtype=float)
 avg=np.average(probs,axis=0,weights=weights if hist else np.maximum(mass,1))
 for t in range(5):
  validation.append(dict(doc_id=d,topic=f'T{t+1}',role='historical' if hist else 'projection',archived=expected[t],recovered=avg[t],absolute_error=abs(avg[t]-expected[t])))
  j=np.argmax(np.where(mass>0,probs[:,t],-1));i=ix2[j]
  samples.append(dict(doc_id=d,line=i+1,topic=f'T{t+1}',probability=probs[j,t],wording=ss[i],context='\n'.join(ss[max(0,i-2):i+3])))
 for i,p,m in zip(ix2,probs,mass):
  rows.append(dict(doc_id=d,line=i+1,vocabulary_mass=m,**{f'T{k+1}':a for k,a in enumerate(p)}))
save(validation,'Topic-Profiles');save(samples,'Topic-Segments');save(rows,'Segment-Probabilities')
assert max(v['absolute_error'] for v in validation)<1e-5
