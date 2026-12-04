"""Confere a normalizacao e reproduz o EBF no material PSSD recuperado."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

root = Path(__file__).resolve().parent
data = root.parent / 'PSSD' / 'Usable_Data'
if not data.is_dir():
    data = root.parent / 'work' / 'pssd_fisica'

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while block := f.read(8 * 1024 * 1024): h.update(block)
    return h.hexdigest()

paths = [data / name for name in ('uncollided_added.csv', 'relative_factors_data.csv', 'EBF_data.csv')]
if digest(paths[1]) != '28005c2df2cf12a7b3c6766f8f2a0089b6d2620f14fdaed27c6ea3f8626b9e5a':
    raise SystemExit('Hash dos fatores relativos divergente')
a, b, ebf = [pd.read_csv(p) for p in paths]
keys = ['Atomic Number', 'Energy', 'Mean Free Path']
if len(a) != 32384 or len(b) != len(a) or len(ebf) != len(a):
    raise SystemExit('Quantidade de linhas divergente')
if not np.allclose(a[keys], b[keys], atol=1e-12, rtol=0):
    raise SystemExit('Chaves dos fatores relativos divergentes')
if not np.allclose(a[keys], ebf[keys], atol=1e-12, rtol=0):
    raise SystemExit('Chaves do EBF divergentes')
cols = [x for x in b.columns if x.startswith('Flux_')]
if len(cols) != 30: raise SystemExit('Colunas espectrais divergentes')
u = a['Flux_Uncollided'].to_numpy(float)
raw = a[cols].to_numpy(float)
relative = b[cols].to_numpy(float)
if np.any(u <= 0): raise SystemExit('Fluencia nao colidida nao positiva')
calculated = raw / u[:, None]
if not np.allclose(calculated, relative, rtol=1e-10, atol=1e-10):
    raise SystemExit('Normalizacao divergente')

# Replicacao literal da regra do arquivo recuperado 10. EBFs_generation.py.
DE = np.array([0,.01,.015,.02,.03,.04,.05,.06,.08,.1,.15,.2,.3,.4,.5,.6,.8,1.,1.25,1.5,2.,3.,4.,5.,6.,8.,10.])
DF = np.array([0,2.24e-13,9.47e-14,5.10e-14,2.18e-14,1.29e-14,9.70e-15,8.64e-15,9.12e-15,1.10e-14,1.77e-14,2.53e-14,4.08e-14,5.58e-14,7.02e-14,8.39e-14,1.09e-13,1.32e-13,1.58e-13,1.81e-13,2.22e-13,2.92e-13,3.54e-13,4.12e-13,4.68e-13,5.78e-13,6.86e-13])
edges = np.array([0,.01,.015,.02,.03,.04,.05,.06,.08,.1,.15,.2,.3,.4,.5,.6,.8,1.,1.022,1.25,1.5,2.,2.044,3.,4.,5.,6.,7.,8.,9.,10.])
f = interp1d(DE, DF, kind='cubic', fill_value='extrapolate')
weights = np.abs((f(edges[:-1]) + f(edges[1:])) / 2)
derived = (raw @ weights) / (u * f(a['Energy'].to_numpy(float)))
reference = ebf['EBF'].to_numpy(float)
if not np.allclose(derived, reference, rtol=1e-10, atol=1e-10):
    raise SystemExit('EBF reconstruido diverge do arquivo de referencia')

report = {
    'linhas': len(a), 'grupos': len(cols),
    'sha256': {p.name: digest(p) for p in paths},
    'normalizacao_conferida': True,
    'normalizacao_maior_erro_relativo': float(np.max(np.abs(calculated-relative)/np.maximum(np.abs(relative),1e-300))),
    'ebf_reproduzido': True,
    'ebf_maior_erro_relativo': float(np.max(np.abs(derived-reference)/np.maximum(np.abs(reference),1e-300))),
    'ressalvas': [
        'Reproducao da regra do codigo recuperado, nao validacao independente da fisica.',
        'EBF usa coeficientes cuja grandeza e procedencia devem ser confirmadas; nao confundir automaticamente com buildup de fluencia.',
        'O tratamento de zeros nas previsoes continua pendente; valores de referencia nao podem ser usados como mascara das predicoes em inferencia.',
        'A identidade dos dados originais com esta copia e a inclusao da componente nao colidida devem ser verificadas antes de inferir buildup total.'
    ]
}
(root/'auditoria_normalizacao_pssd.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
print(json.dumps(report,indent=2,ensure_ascii=False))
