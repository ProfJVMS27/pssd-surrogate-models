#!/usr/bin/env python3
"""Permutation importance e dependencia parcial dos modelos congelados PSSD.

Analise descritiva posterior ao teste; nao seleciona ou ajusta modelos.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from autogluon.tabular import TabularPredictor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--base', type=Path, required=True)
parser.add_argument('--saida', type=Path, required=True)
a = parser.parse_args()
base, out = a.base, a.saida
out.mkdir(parents=True, exist_ok=False)
features = ['Z', 'E_in', 't']
bins = [f'bin_{i}' for i in range(1, 31)]
paths = {
    base/'data/Usable_Data.csv': '0a47a0c2dd3adff1f3b0b697fc85905edfc7836bd1716ab658b11f1c60532ef6',
    base/'results/split_seed42/splits.csv': '68a2aca5e0f21131baf1242e3812fa6eb1bc25fa55ded6fd2b5115ecfe1e409a',
}
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()
for path, expected in paths.items():
    if sha(path) != expected: raise RuntimeError(f'Hash divergente: {path}')
df = pd.read_csv(base/'data/Usable_Data.csv')
split = pd.read_csv(base/'results/split_seed42/splits.csv')
if not np.array_equal(split.row_id, np.arange(len(df))): raise RuntimeError('IDs de particao inconsistentes')
train = split.loc[split['split']=='train', 'row_id'].to_numpy()
test = split.loc[split['split']=='test', 'row_id'].to_numpy()
rng = np.random.default_rng(42)
test_ids = rng.choice(test, size=500, replace=False)
train_ids = rng.choice(train, size=300, replace=False)
x = df.loc[test_ids, features].reset_index(drop=True)
y = df.loc[test_ids, bins].to_numpy(float)
reference = df.loc[train_ids, features].reset_index(drop=True)
blocks = [x.copy()]
descriptions = [{'type':'baseline'}]
for col in features:
    for repeat in range(5):
        block = x.copy(); block[col] = rng.permutation(block[col].to_numpy())
        blocks.append(block); descriptions.append({'type':'permutation','feature':col,'repeat':repeat})
for col in features:
    grid = np.unique(np.quantile(df.loc[train, col].to_numpy(float), np.linspace(0.05,0.95,9)))
    for value in grid:
        block = reference.copy(); block[col] = value
        blocks.append(block); descriptions.append({'type':'pdp','feature':col,'value':float(value)})
all_x = pd.concat(blocks, ignore_index=True)
sizes = np.array([len(b) for b in blocks]); offsets = np.r_[0, np.cumsum(sizes)]
print(f'Amostras de teste={len(x)}, fundo PDP={len(reference)}, blocos={len(blocks)}, linhas={len(all_x)}',flush=True)
run = base/'results/campanhas/autogluon_completo_v2_qvdJ85Uv'
mlp = base/'results/campanhas/mlp_l47RaX90'
sx = joblib.load(mlp/'scaler_x.joblib'); sy = joblib.load(mlp/'scaler_y.joblib')
model = tf.keras.models.load_model(mlp/'continuacao_AQQZz190/modelo_continuado.keras',compile=False)
results = {}
t0 = time.monotonic()
for name in ['mlp','autogluon']:
    print(f'===== {name.upper()} =====',flush=True)
    if name == 'mlp':
        pred = sy.inverse_transform(model(sx.transform(all_x[features].to_numpy(float)).astype('float32'),training=False).numpy())
    else:
        chain = all_x.copy(); chain['Z'] = np.rint(chain['Z']).astype(int)
        pred = np.empty((len(chain),30))
        for j, label in enumerate(bins):
            start = time.monotonic()
            path = (base/'results/pilotos/autogluon_600s_pcwevCtR/modelo/bin_1' if j==0 else
                    base/'results/pilotos/complemento_bin2_5GHTYWJ6/modelo_bin_2' if j==1 else run/'modelos'/label)
            predictor = TabularPredictor.load(str(path))
            values = np.asarray(predictor.predict(chain),float)
            pred[:,j] = values; chain[label] = values
            elapsed = time.monotonic()-t0; eta = elapsed/(j+1)*(29-j)
            print(f'AutoGluon {j+1}/30 | bin {time.monotonic()-start:.1f}s | decorrido {elapsed:.1f}s | estimativa {eta:.1f}s',flush=True)
    if pred.shape != (len(all_x),30) or not np.isfinite(pred).all(): raise RuntimeError(f'Predicoes invalidas: {name}')
    saved = pd.read_csv(base/f'results/avaliacoes_teste/teste_congelado_onsxc50d/predicoes_{name}.csv').set_index('row_id').loc[test_ids,bins].to_numpy(float)
    if not np.allclose(pred[:len(x)],saved,atol=2e-5,rtol=1e-5): raise RuntimeError(f'Linha base nao reproduz o teste congelado: {name}')
    rmse = lambda arr: float(np.sqrt(np.mean((arr-y)**2)))
    ref = rmse(pred[:len(x)])
    for i, spec in enumerate(descriptions[1:],1):
        item = dict(spec,model=name)
        val = pred[offsets[i]:offsets[i+1]]
        if spec['type']=='permutation': item.update(rmse=rmse(val),baseline_rmse=ref,delta_rmse=rmse(val)-ref)
        else:
            for j in (0,14,29):
                results.setdefault('pdp',[]).append(dict(item,bin=bins[j],mean_encoded=float(val[:,j].mean())))
            continue
        results.setdefault('permutation',[]).append(item)
    print(f'{name} concluido | decorrido {time.monotonic()-t0:.1f}s',flush=True)
for kind, rows in results.items(): pd.DataFrame(rows).to_csv(out/f'{kind}.csv',index=False)
imp = pd.DataFrame(results['permutation'])
fig, axes = plt.subplots(1,2,figsize=(9,4),sharey=True)
for ax, name in zip(axes,['autogluon','mlp']):
    group = imp[imp.model==name].groupby('feature')['delta_rmse']
    mean = group.mean().reindex(features); std = group.std().reindex(features)
    ax.bar(features,mean,yerr=std,capsize=3); ax.set_title(name); ax.set_xlabel('Feature')
axes[0].set_ylabel('Increase in encoded-scale RMSE'); fig.tight_layout()
fig.savefig(out/'permutation_importance.pdf'); plt.close(fig)
pdp = pd.DataFrame(results['pdp'])
fig, axes = plt.subplots(3,3,figsize=(11,8))
for row, col in enumerate(features):
    for j, label in enumerate(['bin_1','bin_15','bin_30']):
        ax=axes[row,j]
        for name in ['autogluon','mlp']:
            sub=pdp[(pdp.model==name)&(pdp.feature==col)&(pdp['bin']==label)].sort_values('value')
            ax.plot(sub.value,sub.mean_encoded,marker='o',label=name)
        ax.set_title(f'{label}: {col}'); ax.set_xlabel(col); ax.set_ylabel('Mean encoded prediction')
axes[0,0].legend(); fig.tight_layout(); fig.savefig(out/'partial_dependence.pdf'); plt.close(fig)
manifest = {'seed':42,'test_row_ids':test_ids.tolist(),'pdp_background_train_row_ids':train_ids.tolist(),
            'permutation_repetitions':5,'pdp_quantiles':list(np.linspace(.05,.95,9)),
            'metric':'RMSE global na escala codificada incluindo marcador de zero',
            'input_sha256':{p.name:h for p,h in paths.items()}, 'script_sha256':sha(Path(__file__)),
            'seconds':time.monotonic()-t0,
            'caveats':['Analise posterior ao teste; nao selecionar modelos.',
                       'Permutacao e PDP podem gerar combinacoes fisicas nao observadas.',
                       'PDP em tres bins codificados; nao sao efeitos causais.']}
(out/'manifesto.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print(f'CONCLUIDO: {out}',flush=True)
