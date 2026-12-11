from pathlib import Path
import pandas as pd
import hashlib
import os
root=Path(os.environ['LEXILAW_CONTROLLED_RUN']).resolve()
inputs=root/'Inputs'
out=root
def get(name):return pd.read_csv(inputs/name)
def save(rows,name):pd.DataFrame(rows).to_csv(root/(name+'.csv'),index=False,encoding='utf-8-sig')
def lines(doc):return (inputs/'texts'/(doc+'.txt')).read_bytes().decode('utf8').splitlines()
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
