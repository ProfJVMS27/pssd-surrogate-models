#!/usr/bin/env python3
"""Busca MLP PSSD com validação, persistência e retomada; nunca avalia teste."""
import hashlib, json, os, platform, sys, time
from pathlib import Path
import joblib
import numpy as np
import optuna
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

PROJECT, RUN = map(Path, sys.argv[1:3])
DATA = PROJECT / 'data' / 'Usable_Data.csv'
SPLIT = PROJECT / 'results' / 'split_seed42' / 'splits.csv'
FEATURES = ['Z', 'E_in', 't']
BINS = [f'bin_{i}' for i in range(1, 31)]
EXPECTED = ['0a47a0c2dd3adff1f3b0b697fc85905edfc7836bd1716ab658b11f1c60532ef6', '68a2aca5e0f21131baf1242e3812fa6eb1bc25fa55ded6fd2b5115ecfe1e409a']
TRIALS = int(os.environ.get('PSSD_TRIALS', '30'))
EPOCHS = int(os.environ.get('PSSD_EPOCHS', '200'))
PATIENCE, SEED = 20, 42
if not 1 <= TRIALS <= 30 or not 1 <= EPOCHS <= 200:
    raise ValueError('Limites de teste inválidos.')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()

def main():
    if [digest(DATA), digest(SPLIT)] != EXPECTED: raise ValueError('Hashes de dados/partições não correspondem.')
    RUN.mkdir(parents=True, exist_ok=True)
    script_hash = digest(Path(__file__))
    config = {'data_sha256':EXPECTED[0], 'split_sha256':EXPECTED[1], 'script_sha256':script_hash, 'trials':TRIALS, 'epochs_max':EPOCHS, 'early_stopping_patience':PATIENCE, 'seed':SEED, 'objective':'mean per-bin RMSE in original coded scale', 'python':platform.python_version(), 'tensorflow':tf.__version__, 'optuna':optuna.__version__, 'numpy':np.__version__, 'pandas':pd.__version__, 'sklearn':sklearn.__version__}
    conf = RUN / 'config.json'
    if conf.exists() and json.loads(conf.read_text(encoding='utf8')) != config: raise ValueError('Configuração ou versões divergentes: crie uma nova execução.')
    if not conf.exists(): conf.write_text(json.dumps(config, indent=2)+'\n', encoding='utf8')
    data = pd.read_csv(DATA); split = pd.read_csv(SPLIT)
    if list(data.columns) != FEATURES+BINS or len(data)!=32384 or len(split)!=len(data): raise ValueError('Formato de dados inesperado.')
    if not np.array_equal(split.row_id.to_numpy(), np.arange(len(data))): raise ValueError('IDs inválidos.')
    if not np.allclose(data[FEATURES],split[FEATURES],rtol=0,atol=1e-12): raise ValueError('Chaves divergentes.')
    if split['split'].value_counts().to_dict() != {'train':20725,'validation':5182,'test':6477}: raise ValueError('Partições inválidas.')
    ti=split.loc[split['split']=='train','row_id'].to_numpy(); vi=split.loc[split['split']=='validation','row_id'].to_numpy()
    xt=data.loc[ti,FEATURES].to_numpy(float); yt=data.loc[ti,BINS].to_numpy(float)
    xv=data.loc[vi,FEATURES].to_numpy(float); yv=data.loc[vi,BINS].to_numpy(float)
    if not all(np.isfinite(a).all() for a in (xt,yt,xv,yv)): raise ValueError('Valores não finitos.')
    sx=StandardScaler().fit(xt); sy=StandardScaler().fit(yt)
    xt=sx.transform(xt).astype('float32'); yt=sy.transform(yt).astype('float32'); xv=sx.transform(xv).astype('float32')
    joblib.dump(sx,RUN/'scaler_x.joblib'); joblib.dump(sy,RUN/'scaler_y.joblib')
    storage='sqlite:///'+(RUN/'optuna.sqlite3').resolve().as_posix()
    study=optuna.create_study(study_name='pssd_mlp',storage=storage,load_if_exists=True,direction='minimize',sampler=optuna.samplers.TPESampler(seed=SEED))
    completed=sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials)
    remaining=max(0,TRIALS-completed); started=time.monotonic(); durations=[]
    print(f'Busca: {completed}/{TRIALS} completas; faltam {remaining}. Teste não utilizado.',flush=True)
    def objective(trial):
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(SEED+trial.number)
        layers=trial.suggest_int('layers',2,4); units=trial.suggest_categorical('units',[64,128,256]); dropout=trial.suggest_float('dropout',0,0.2)
        l2=trial.suggest_float('l2',1e-7,1e-3,log=True); lr=trial.suggest_float('learning_rate',1e-4,3e-3,log=True); batch=trial.suggest_categorical('batch_size',[64,128,256])
        model=tf.keras.Sequential([tf.keras.layers.Input(shape=(3,))])
        for i in range(layers):
            model.add(tf.keras.layers.Dense(max(16,units//(2**i)),activation='relu',kernel_regularizer=tf.keras.regularizers.l2(l2)))
            model.add(tf.keras.layers.Dropout(dropout))
        model.add(tf.keras.layers.Dense(30)); model.compile(optimizer=tf.keras.optimizers.Adam(lr),loss='mse')
        target=RUN/f'trial_{trial.number:04d}.keras'; epoch_start=[0.0]; trial_start=time.monotonic()
        class Metric(tf.keras.callbacks.Callback):
            def on_epoch_begin(self,epoch,logs=None): epoch_start[0]=time.monotonic()
            def on_epoch_end(self,epoch,logs=None):
                pred=sy.inverse_transform(self.model(xv,training=False).numpy()); score=float(np.mean(np.sqrt(np.mean((pred-yv)**2,axis=0))))
                if not np.isfinite(score): raise ValueError('Métrica não finita.')
                logs['val_rmse_codificado']=score
                now=time.monotonic(); avg=sum(durations)/len(durations) if durations else None
                eta=f'{avg*max(0,TRIALS-completed-len(durations)-1):.0f}s' if avg is not None else 'indisponível até terminar uma tentativa'
                print(f'Tentativa {trial.number} | época {epoch+1}/{EPOCHS} | RMSE {score:.6f} | época {now-epoch_start[0]:.1f}s | tentativa {now-trial_start:.0f}s | busca {now-started:.0f}s | restante estimado {eta}',flush=True)
        callbacks=[Metric(),tf.keras.callbacks.ModelCheckpoint(str(target),monitor='val_rmse_codificado',mode='min',save_best_only=True),tf.keras.callbacks.EarlyStopping(monitor='val_rmse_codificado',mode='min',patience=PATIENCE,restore_best_weights=True)]
        hist=model.fit(xt,yt,epochs=EPOCHS,batch_size=batch,verbose=0,callbacks=callbacks)
        score=float(min(hist.history['val_rmse_codificado'])); best_epoch=int(np.argmin(hist.history['val_rmse_codificado'])+1)
        pd.DataFrame(hist.history).to_csv(RUN/f'trial_{trial.number:04d}_historico.csv',index=False)
        trial.set_user_attr('best_epoch',best_epoch); trial.set_user_attr('checkpoint',target.name)
        durations.append(time.monotonic()-trial_start)
        print(f'Tentativa {trial.number} concluída | melhor época {best_epoch} | RMSE {score:.6f} | duração {durations[-1]:.1f}s',flush=True)
        return score
    if remaining: study.optimize(objective,n_trials=remaining,n_jobs=1)
    study.trials_dataframe().to_csv(RUN/'optuna_tentativas.csv',index=False)
    best=study.best_trial; checkpoint=RUN/best.user_attrs['checkpoint']; model=tf.keras.models.load_model(checkpoint)
    pred=sy.inverse_transform(model(xv,training=False).numpy()); score=float(np.mean(np.sqrt(np.mean((pred-yv)**2,axis=0))))
    if not np.isclose(score,best.value,rtol=1e-5,atol=1e-6): raise RuntimeError('Métrica do modelo recarregado não corresponde ao Optuna.')
    preds=pd.DataFrame(pred,columns=BINS); preds.insert(0,'row_id',vi); preds.to_csv(RUN/'predicoes_validacao.csv',index=False)
    report={'best_trial':best.number,'best_value':best.value,'best_params':best.params,'best_epoch':best.user_attrs['best_epoch'],'checkpoint':checkpoint.name,'complete_trials':sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials),'test_used':False,'note':'Seleção otimista em validação; retomadas preservam tentativas, mas podem alterar sequência TPE.'}
    (RUN/'resumo.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf8'); print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
