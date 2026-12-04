#!/usr/bin/env python3
"""Small CPU-only compatibility pilot, not final research results."""
import hashlib, json, os, platform, random, time
from pathlib import Path
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','4')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import pandas as pd
import sklearn
import joblib
import optuna
import tensorflow as tf
import autogluon.core
from autogluon.tabular import TabularPredictor
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/'data'/'Usable_Data.csv'
SPLIT=ROOT/'results'/'split_seed42'/'splits.csv'
HASH='0a47a0c2dd3adff1f3b0b697fc85905edfc7836bd1716ab658b11f1c60532ef6'
FEATURES=['Z','E_in','t']
LABELS=[f'bin_{i}' for i in range(1,31)]

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def main():
 if sha(INPUT)!=HASH:raise ValueError('Dataset hash mismatch')
 data=pd.read_csv(INPUT); splits=pd.read_csv(SPLIT)
 if len(data)!=32384 or len(splits)!=len(data) or not splits.row_id.is_unique:raise ValueError('Invalid split')
 if not np.array_equal(splits.row_id.to_numpy(),np.arange(len(data))):raise ValueError('Row order mismatch')
 if not np.allclose(data[FEATURES].to_numpy(),splits[FEATURES].to_numpy()):raise ValueError('Physical keys mismatch')
 counts=splits['split'].value_counts().to_dict()
 if counts!={'train':20725,'validation':5182,'test':6477}:raise ValueError(f'Invalid split counts: {counts}')
 # Fixed subsamples of training/validation only; no evaluation on held-out test.
 rng=np.random.default_rng(2026)
 train_ix=rng.choice(splits.loc[splits['split']=='train','row_id'].to_numpy(),size=1200,replace=False)
 val_ix=rng.choice(splits.loc[splits['split']=='validation','row_id'].to_numpy(),size=300,replace=False)
 tr=data.iloc[train_ix].reset_index(drop=True); va=data.iloc[val_ix].reset_index(drop=True)
 run=ROOT/'results'/'pilotos'/time.strftime('%Y%m%d_%H%M%S')
 run.mkdir(parents=True,exist_ok=False)
 print('PILOT OUTPUT:',run,flush=True)
 config={'purpose':'compatibility pilot only; not final or test metrics','seed':2026,'dataset_sha256':sha(INPUT),'split_sha256':sha(SPLIT),'pilot_training_count':len(tr),'pilot_validation_count':len(va),'autogluon_bins':['bin_1','bin_2'],'autogluon_model':'ExtraTrees, 20 trees','optuna_trials':2,'epochs_per_trial':2,'cpu_limit_per_fit':4,'gpu':False,'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,'autogluon':autogluon.core.__version__,'optuna':optuna.__version__,'tensorflow':tf.__version__}}
 (run/'config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
 pd.DataFrame({'row_id':train_ix,'split':'train'}).to_csv(run/'pilot_train_ids.csv',index=False)
 pd.DataFrame({'row_id':val_ix,'split':'validation'}).to_csv(run/'pilot_validation_ids.csv',index=False)

 print('=== AUTOGLUON: TWO-BIN CHAIN ===',flush=True);t0=time.monotonic()
 xt=tr[FEATURES].copy();xv=va[FEATURES].copy();ag_results={}
 for label in LABELS[:2]:
  train_frame=xt.copy();train_frame[label]=tr[label]
  val_frame=xv.copy();val_frame[label]=va[label]
  path=run/'autogluon'/label
  model=TabularPredictor(label=label,problem_type='regression',eval_metric='rmse',path=str(path),verbosity=1)
  model.fit(train_data=train_frame,tuning_data=val_frame,hyperparameters={'XT':{'n_estimators':20}},num_cpus=4,num_gpus=0)
  before=np.asarray(model.predict(xv),dtype=float)
  loaded=TabularPredictor.load(str(path));after=np.asarray(loaded.predict(xv),dtype=float)
  if not np.allclose(before,after,rtol=1e-6,atol=1e-7):raise RuntimeError('AutoGluon reload mismatch')
  xt[label]=np.asarray(model.predict(xt),dtype=float);xv[label]=after
  ag_results[label]={'validation_rmse_log10':float(np.sqrt(np.mean((after-va[label].to_numpy())**2)))}
 pd.DataFrame({'row_id':val_ix,'bin_1':xv['bin_1'],'bin_2':xv['bin_2']}).to_csv(run/'autogluon_validation_predictions.csv',index=False)
 ag_results['elapsed_seconds']=time.monotonic()-t0

 print('=== OPTUNA + MLP: TWO TRIALS ===',flush=True);t0=time.monotonic()
 random.seed(2026);np.random.seed(2026);tf.keras.utils.set_random_seed(2026)
 sx=StandardScaler().fit(tr[FEATURES]);sy=StandardScaler().fit(tr[LABELS])
 xtr=sx.transform(tr[FEATURES]).astype('float32');xva=sx.transform(va[FEATURES]).astype('float32')
 ytr=sy.transform(tr[LABELS]).astype('float32');yva=sy.transform(va[LABELS]).astype('float32')
 joblib.dump(sx,run/'scaler_x.joblib');joblib.dump(sy,run/'scaler_y.joblib')
 def objective(trial):
  tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(2026+trial.number)
  units=trial.suggest_categorical('units',[32,64]);rate=trial.suggest_float('learning_rate',1e-4,1e-3,log=True)
  model=tf.keras.Sequential([tf.keras.layers.Input(shape=(3,)),tf.keras.layers.Dense(units,activation='relu'),tf.keras.layers.Dense(30)])
  model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate),loss='mse')
  history=model.fit(xtr,ytr,validation_data=(xva,yva),epochs=2,batch_size=64,verbose=0)
  model.save(run/f'mlp_trial_{trial.number}.keras')
  return float(history.history['val_loss'][-1])
 study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=2026))
 study.optimize(objective,n_trials=2,n_jobs=1)
 study.trials_dataframe().to_csv(run/'optuna_trials.csv',index=False)
 best=run/f'mlp_trial_{study.best_trial.number}.keras';net=tf.keras.models.load_model(best)
 first=net(xva,training=False).numpy();net2=tf.keras.models.load_model(best);second=net2(xva,training=False).numpy()
 if not np.allclose(first,second,rtol=1e-6,atol=1e-7):raise RuntimeError('MLP reload mismatch')
 pred=sy.inverse_transform(first);out=pd.DataFrame(pred,columns=LABELS);out.insert(0,'row_id',val_ix);out.to_csv(run/'mlp_validation_predictions.csv',index=False)
 mlp={'best_trial':study.best_trial.number,'best_params':study.best_params,'validation_mse_scaled':float(study.best_value),'elapsed_seconds':time.monotonic()-t0}
 report={'pilot_only':True,'test_used':False,'autogluon':ag_results,'mlp':mlp,'caution':'Pilot model configurations are intentionally small and not research comparisons.'}
 (run/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
 print(json.dumps(report,indent=2,ensure_ascii=False),flush=True);print('PILOT COMPLETE:',run,flush=True)
if __name__=='__main__':main()
