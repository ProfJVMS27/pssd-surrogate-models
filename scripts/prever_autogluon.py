#!/usr/bin/env python3
"""Executa a cadeia PSSD a partir de uma pasta contendo bin_1 ... bin_30.

Use apenas arquivos de modelo confiaveis: AutoGluon carrega objetos serializados.
Os resultados sao valores codificados na escala usada no treinamento.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modelos', type=Path, required=True,
                        help='Diretorio com subpastas bin_1 a bin_30')
    parser.add_argument('--entrada', type=Path, required=True,
                        help='CSV com colunas Z, E_in e t')
    parser.add_argument('--saida', type=Path, required=True,
                        help='CSV de saida; nao deve existir')
    args = parser.parse_args()

    if args.saida.exists():
        raise SystemExit(f'Arquivo de saida ja existe: {args.saida}')
    paths = [args.modelos / f'bin_{i}' for i in range(1, 31)]
    missing = [str(p) for p in paths if not (p / 'predictor.pkl').is_file()]
    if missing:
        raise SystemExit('Modelos ausentes ou incompletos:\n' + '\n'.join(missing))
    features = ['Z', 'E_in', 't']
    data = pd.read_csv(args.entrada)
    if any(col not in data for col in features) or data.empty:
        raise SystemExit('A entrada deve conter linhas e colunas Z, E_in e t.')
    chain = data[features].copy()
    for col in features:
        chain[col] = pd.to_numeric(chain[col], errors='raise')
    if not np.isfinite(chain.to_numpy()).all():
        raise SystemExit('Ha valores nao finitos nas entradas.')
    if not np.all(chain['Z'] == np.rint(chain['Z'])):
        raise SystemExit('Z deve conter numeros inteiros.')
    chain['Z'] = chain['Z'].astype(int)
    predictions = pd.DataFrame(index=chain.index)
    start = time.monotonic()
    for i, path in enumerate(paths, 1):
        model = TabularPredictor.load(str(path))
        values = np.asarray(model.predict(chain), dtype=float)
        if values.shape != (len(chain),) or not np.isfinite(values).all():
            raise RuntimeError(f'Predicoes invalidas em bin_{i}.')
        name = f'bin_{i}'
        predictions[name] = values
        chain[name] = values
        elapsed = time.monotonic() - start
        print(f'{name}: {i}/30 | decorrido {elapsed:.1f}s | '
              f'restante estimado {elapsed / i * (30-i):.1f}s', flush=True)
    if 'row_id' in data:
        predictions.insert(0, 'row_id', data['row_id'])
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    # Escreve apenas depois de todas as 30 previsoes terminarem.
    with args.saida.open('x', encoding='utf-8', newline='') as output:
        predictions.to_csv(output, index=False)
    print(f'Previsoes salvas em: {args.saida}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'Erro: {exc}', file=sys.stderr)
        raise
