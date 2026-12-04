"""Adapta o scatter de Fatores de buildup (PSSD).py aos 30 grupos."""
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
out = BASE / 'figuras'; out.mkdir(exist_ok=True)
df = pd.read_csv(source)
truth = df['soma_relativa_ref'].to_numpy()
assert len(df) == 6477 and np.isfinite(truth).all() and (truth > 0).all()
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, label, col in zip(axes, ['MLP + Optuna', 'AutoGluon'], ['soma_relativa_mlp', 'soma_relativa_autogluon']):
    pred = df[col].to_numpy()
    assert np.isfinite(pred).all() and (pred > 0).all()
    lim = [min(truth.min(), pred.min()), max(truth.max(), pred.max())]
    ax.scatter(truth, pred, s=4, alpha=.25, rasterized=True)
    ax.plot(lim, lim, 'r--', lw=1); ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_title(label); ax.set_xlabel('Reference 30-group ratio'); ax.set_ylabel('Predicted 30-group ratio')
fig.tight_layout(); fig.savefig(out / 'buildup_factor_scatter.pdf'); plt.close(fig)
manifest = {'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'rows': len(df),
            'historical_origin': 'Fatores de buildup (PSSD).py', 'figure': 'buildup_factor_scatter.pdf',
            'note': 'Razao de 30 grupos; interpretacao depende da componente nao colidida no tally.'}
(out / 'manifesto_buildup.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(json.dumps(manifest, indent=2))
