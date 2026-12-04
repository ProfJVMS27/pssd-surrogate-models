#!/usr/bin/env python3
"""Verifica os arquivos tabulares e as metricas reportadas do pacote PSSD."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_HASHES = {
    'dados/Usable_Data.csv': '0a47a0c2dd3adff1f3b0b697fc85905edfc7836bd1716ab658b11f1c60532ef6',
    'dados/relative_factors_data.csv': '28005c2df2cf12a7b3c6766f8f2a0089b6d2620f14fdaed27c6ea3f8626b9e5a',
    'dados/splits.csv': '68a2aca5e0f21131baf1242e3812fa6eb1bc25fa55ded6fd2b5115ecfe1e409a',
}
EXPECTED = {'autogluon': 0.01457809717188478, 'mlp': 0.11252283971473605,
            'gam_ridge': 0.6877893272223503, 'ridge': 1.3721277019340978}

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

for name, expected in INPUT_HASHES.items():
    actual = sha(ROOT/name)
    if actual != expected: raise RuntimeError(f'Hash divergente: {name}: {actual}')
    print(f'OK: {name}')

bins = [f'bin_{i}' for i in range(1,31)]
data = pd.read_csv(ROOT/'dados/Usable_Data.csv')
split = pd.read_csv(ROOT/'dados/splits.csv')
if len(data) != 32384 or not np.array_equal(split.row_id, np.arange(len(data))):
    raise RuntimeError('Dados e IDs de particao inconsistentes')
ids = split.loc[split['split'].eq('test'),'row_id'].to_numpy()
if len(ids)!=6477: raise RuntimeError('Quantidade de teste incorreta')
y = data.loc[ids,bins].to_numpy(float)
for model, expected in EXPECTED.items():
    pred = pd.read_csv(ROOT/f'resultados/predicoes_{model}.csv')
    if not np.array_equal(pred.row_id,ids): raise RuntimeError(f'IDs divergentes: {model}')
    v = pred[bins].to_numpy(float)
    if not np.isfinite(v).all(): raise RuntimeError(f'Predicoes nao finitas: {model}')
    rmse = float(np.mean(np.sqrt(np.mean((v-y)**2,axis=0))))
    if not np.isclose(rmse,expected,rtol=0,atol=1e-8):
        raise RuntimeError(f'RMSE divergente para {model}: {rmse}')
    print(f'OK: {model}: RMSE medio codificado = {rmse:.10f}')
print('Verificacao dos dados, particoes e metricas concluida; nao carrega modelos treinados.')
