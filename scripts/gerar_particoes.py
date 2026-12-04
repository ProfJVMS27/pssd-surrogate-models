#!/usr/bin/env python3
"""Create fixed non-overlapping train/validation/test indices for a new experiment."""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parents[1]
EXPECTED='0a47a0c2dd3adff1f3b0b697fc85905edfc7836bd1716ab658b11f1c60532ef6'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--seed',type=int,default=42);args=ap.parse_args()
 data=ROOT/'data'/'Usable_Data.csv'
 if not data.exists(): data=ROOT/'dados'/'Usable_Data.csv'
 if digest(data)!=EXPECTED:raise SystemExit('Dataset divergente do identificado na auditoria.')
 df=pd.read_csv(data); keys=['Z','E_in','t']
 if df.duplicated(keys).any():raise SystemExit('A chave física contém duplicatas.')
 indices=np.arange(len(df)); strata=df.Z.astype('int').astype(str)+'|'+df.E_in.astype(str)
 trainval,test=train_test_split(indices,test_size=0.20,random_state=args.seed,stratify=strata)
 train,val=train_test_split(trainval,test_size=0.20,random_state=args.seed,stratify=strata.iloc[trainval])
 sets=[set(train),set(val),set(test)]
 if any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3)) or len(set.union(*sets))!=len(df):
  raise SystemExit('Erro: partições sobrepostas ou incompletas.')
 # Creation fails rather than overwrite a previous experiment.
 args.output.mkdir(parents=True,exist_ok=False)
 result=df[keys].copy();result.insert(0,'row_id',indices);result['split']='';result.loc[train,'split']='train';result.loc[val,'split']='validation';result.loc[test,'split']='test'
 result.to_csv(args.output/'splits.csv',index=False)
 meta={'seed':args.seed,'source_sha256':EXPECTED,'row_count':len(df),'counts':{name:len(part) for name,part in zip(['train','validation','test'],[train,val,test])},'strata':'Z and E_in','test_fraction':0.20,'validation_fraction_of_trainval':0.20,'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__},'caveat':'New experimental split; dataset has previously been examined. Not an external independent dataset.'}
 (args.output/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');print(json.dumps(meta,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
