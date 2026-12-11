from common import *
# Interpretive readings for the document-balanced exemplars used in the compact evidence table.
entries=[
('EU_2024',939,'Institutional citation','EU legislature','Cite','Earlier regulations','None in the focal line','Continuation of a citation list','Repeated jurisdiction markers can drive a posterior.'),
('US_2023',653,'Executive coordination','Secretary of HHS with other secretaries','Establish a task force and develop a plan','Responsible AI use in health','shall','Consultation, deadlines and possible regulatory action as appropriate','Agency assignment and strategic planning share one segment.'),
('US_2025',40,'AI leadership and security','Executive branch','Describe policy and earlier direction','US AI leadership','will promote; directed','Executive statement and historical reference','Political rationale rather than a test of technical safety.'),
('GB_2024',584,'Capacity development','Government','Fund collaboration','Regulator capabilities','will enable','Description of funding and anticipated effects','Institutional capacity can register as innovation.'),
('BR_2025',992,'Investigative access','CADE','Order access','Training, validation and test datasets','may order','Concrete evidence and investigation of economic-order violations','Authority to demand access differs from public transparency.'),
('CA_2023',163,'System identification','Signatory organizations subject to code role distinctions','Identify clearly','Systems that could be mistaken for humans','Ensure','Voluntary code; extracted checklist structure','Disclosure to users differs from access for regulators.'),
('US_2023',333,'Model access and risks','Actors mentioned in a risk scenario','Fine-tune or remove safeguards','Widely available model weights','No standalone command in focal line','Part of a list of risks','Description of possible conduct.'),
('EU_2024',3241,'High-risk classification','Classifier of the system under the provision','Determine whether a derogation applies','Impact on health, safety and rights','shall not be considered','Read surrounding classification rule and exception','Refers to an exemption rather than creation of a right.'),
('GB_2024',869,'Discrimination','Users of automated decision processes, implicit','Illustrate possible discrimination','Credit applications and demographic groups','could result','Illustration of possible outcomes','Policy example rather than operative language.'),
('US_2023',71,'Differential privacy','Definitional provision','Define a guarantee','Information about individuals in a group','means','Definition; scope limited to described protections','Definition need not impose a duty.'),
('BR_2025',1032,'Preventive measures','Competent authority','Adopt measures','Administrative proceeding and possible fine','may','Subject to limits and stated evidentiary conditions','Sanctions and preventive supervision can co-occur.'),
('EU_2024',6528,'Fines on public bodies','Member State','Lay down rules','Extent of administrative fines on public bodies','shall','National rules determine extent','This is a rule on competence, not an automatic fine.'),
('GB_2024',3025,'Consultation sampling','Government reporting results','Qualify representativeness','Consultation respondents','may not','Some groups over- or under-represented','Administrative wording without a supervision rule.'),
('EU_2024',779,'Relationship to other law','EU legislature in recital','Preserve existing prohibitions','Data protection, discrimination, consumer and competition law','should not be affected','Recital; read operative provisions','Cross-reference may explain scope rather than create a new rule.'),
('GB_2024',2088,'Data protection','Government discussing data protection','Discuss compliance and scope','Data protection law','in compliance with','Fragmented physical line; adjacent context supplied','Scope discussion rather than new enforcement power.'),
('US_2025',94,'Preemption','Authors of legislative recommendation','Exclude certain state laws from recommendation','Otherwise lawful state AI laws','shall not propose','Specific categories follow','Limits a recommendation rather than invalidating state law.')]
examples=pd.read_csv(root/'Topic-Segments.csv')
rows=[]
for doc,line,concept,actor,action,obj,modal,qual,alt in entries:
 g=examples[(examples.doc_id==doc)&(examples.line==line)].iloc[0]
 rows.append(dict(instrument=doc,line=line,topic=g.topic,probability=g.probability,original_wording=g.wording,neighboring_context=g.context,translation_status='Archived English rendering; Portuguese original requires review' if doc.startswith('BR') else 'Archived English',regulatory_concept=concept,actor=actor,action=action,object=obj,normative_wording=modal,qualification=qual,alternative=alt,legal_review='Required for legal interpretation'))
save(rows,'Topic-Passage-Readings')
