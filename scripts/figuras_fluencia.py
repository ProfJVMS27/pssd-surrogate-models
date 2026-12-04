"""Adapta os graficos de Fase 3 - Analise Estatistica da fluencia (PSSD).py.

Usa resultados congelados em escala fisica; nao reexecuta a formula historica
exp(log10(r)) e nao requer carregamento dos modelos historicos.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
source = BASE / 'resultados_complementares' / 'grandezas_por_amostra.csv'
if not source.exists():
    source = BASE / 'resultados' / 'grandezas_por_amostra.csv'
out = BASE / 'figuras'
out.mkdir(exist_ok=True)
df = pd.read_csv(source)
truth = df['fluencia_30grupos_ref'].to_numpy()
assert len(df) == 6477 and np.isfinite(truth).all() and (truth > 0).all()
fig, ax = plt.subplots(figsize=(6, 5))
errors = []
for label, col in [('AutoGluon', 'fluencia_30grupos_autogluon'), ('MLP + Optuna', 'fluencia_30grupos_mlp')]:
    pred = df[col].to_numpy()
    assert np.isfinite(pred).all() and (pred > 0).all()
    errors.append(100 * np.abs(pred - truth) / truth)
ax.boxplot(errors, labels=['AutoGluon', 'MLP + Optuna'], showfliers=False)
ax.set_yscale('log'); ax.set_ylabel('Absolute relative error (%)')
ax.grid(axis='y', alpha=.25); fig.tight_layout()
fig.savefig(out / 'fluence_relative_errors.pdf'); plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 5))
pred = df['fluencia_30grupos_autogluon'].to_numpy()
ax.scatter(truth, pred, s=5, alpha=.3, rasterized=True)
limits = [min(truth.min(), pred.min()), max(truth.max(), pred.max())]
ax.plot(limits, limits, 'r--', lw=1); ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('Reference 30-group fluence'); ax.set_ylabel('Predicted 30-group fluence')
fig.tight_layout(); fig.savefig(out / 'fluence_scatter.pdf'); plt.close(fig)
manifest = {'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'rows': len(df),
            'figures': ['fluence_relative_errors.pdf', 'fluence_scatter.pdf'],
            'historical_origin': 'Fase 3 - Analise Estatistica da fluencia (PSSD).py',
            'note': 'Adaptacao dos graficos; transformacao historica substituida por resultados reconstruidos.'}
(out / 'manifesto_fluencia.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(json.dumps(manifest, indent=2))
