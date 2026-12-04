import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import hashlib
import json
import platform
import time

import autogluon.core
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import tensorflow as tf
from autogluon.tabular import TabularPredictor
from scipy.stats import wilcoxon
from sklearn.metrics import r2_score

base = Path(os.environ["PSSD_BASE"])
saida = Path(os.environ["PSSD_OUT"])

teste = base / "results/avaliacoes_teste/teste_congelado_onsxc50d"
dados = base / "data/Usable_Data.csv"
relativos = base / "data/relative_factors_data.csv"
particoes = base / "results/split_seed42/splits.csv"

ag = base / "results/campanhas/autogluon_completo_v2_qvdJ85Uv"
mlp = base / "results/campanhas/mlp_l47RaX90"
continuacao = mlp / "continuacao_AQQZz190"

features = ["Z", "E_in", "t"]
chaves_relativas = ["Atomic Number", "Energy", "Mean Free Path"]
bins = [f"bin_{i}" for i in range(1, 31)]
modelos = ["autogluon", "mlp", "gam_ridge", "ridge"]

esperados = {
    dados: "0a47a0c2dd3adff1f3b0b697fc85905edfc7836bd1716ab658b11f1c60532ef6",
    relativos: "28005c2df2cf12a7b3c6766f8f2a0089b6d2620f14fdaed27c6ea3f8626b9e5a",
    particoes: "68a2aca5e0f21131baf1242e3812fa6eb1bc25fa55ded6fd2b5115ecfe1e409a",
}

def sha256(caminho):
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        while bloco := f.read(8 * 1024 * 1024):
            h.update(bloco)
    return h.hexdigest()

def json_seguro(obj):
    if isinstance(obj, dict):
        return {str(k): json_seguro(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_seguro(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    return obj

inicio_total = time.monotonic()

print("===== CONFERINDO ARQUIVOS =====", flush=True)

for caminho, esperado in esperados.items():
    obtido = sha256(caminho)
    if obtido != esperado:
        raise SystemExit(f"Hash divergente: {caminho}")
    print(f"Conferido: {caminho.name}", flush=True)

resumo_teste_path = teste / "resumo.json"
if not resumo_teste_path.is_file():
    raise SystemExit("Resumo do teste anterior não encontrado.")

resumo_teste = json.loads(
    resumo_teste_path.read_text(encoding="utf-8")
)
if resumo_teste.get("teste_avaliado") is not True:
    raise SystemExit("A avaliação anterior não está marcada como concluída.")

df = pd.read_csv(dados)
rel = pd.read_csv(relativos)
split = pd.read_csv(particoes)
fluxos = [c for c in rel.columns if c.startswith("Flux_")]

if list(df.columns) != features + bins or len(fluxos) != 30:
    raise SystemExit("Colunas inesperadas.")

if len(df) != 32384 or len(rel) != len(df) or len(split) != len(df):
    raise SystemExit("Quantidade de linhas divergente.")

if not np.array_equal(split["row_id"].to_numpy(), np.arange(len(df))):
    raise SystemExit("IDs das partições inválidos.")

if not np.allclose(
    df[features].to_numpy(float),
    split[features].to_numpy(float),
    rtol=0, atol=1e-12
):
    raise SystemExit("Chaves da partição divergentes.")

if not np.allclose(
    df[features].to_numpy(float),
    rel[chaves_relativas].to_numpy(float),
    rtol=0, atol=1e-12
):
    raise SystemExit("Chaves dos fatores relativos divergentes.")

ids = split.loc[split["split"] == "test", "row_id"].to_numpy()
if len(ids) != 6477:
    raise SystemExit("Quantidade inesperada de amostras de teste.")

x = df.loc[ids, features].reset_index(drop=True)
y = df.loc[ids, bins].to_numpy(float)
fisico = rel.loc[ids, fluxos].to_numpy(float)

if not np.isfinite(y).all() or not np.isfinite(fisico).all():
    raise SystemExit("Dados não finitos.")

if (fisico < 0).any():
    raise SystemExit("Fatores relativos negativos.")

positivos = fisico > 0
zeros = fisico == 0

if not np.all(y[zeros] == -5):
    raise SystemExit("Zeros e marcadores divergentes.")

if not np.allclose(
    y[positivos],
    np.log10(fisico[positivos]),
    rtol=0,
    atol=1e-10
):
    raise SystemExit("Transformação logarítmica divergente.")

print(
    f"Teste: {len(ids)} amostras | "
    f"valores positivos: {positivos.sum()} | "
    f"zeros: {zeros.sum()}",
    flush=True
)

predicoes = {}
hashes_predicoes = {}

print("\n===== CARREGANDO PREVISÕES JÁ CALCULADAS =====", flush=True)

for numero, nome in enumerate(modelos, 1):
    caminho = teste / f"predicoes_{nome}.csv"
    tabela = pd.read_csv(caminho)

    if not np.array_equal(tabela["row_id"].to_numpy(), ids):
        raise SystemExit(f"{nome}: IDs das previsões divergentes.")

    pred = tabela[bins].to_numpy(float)

    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise SystemExit(f"{nome}: previsões inválidas.")

    predicoes[nome] = pred
    hashes_predicoes[nome] = sha256(caminho)

    print(f"{numero}/4 {nome}: carregado e conferido", flush=True)

print("\n===== MÉTRICAS E RESÍDUOS =====", flush=True)

linhas_bins = []
resumos = {}
maiores_erros = []

for numero, nome in enumerate(modelos, 1):
    pred = predicoes[nome]
    erro = pred - y
    erro_pos = erro[positivos]

    rmse_bins = np.sqrt(np.mean(erro ** 2, axis=0))
    mae_bins = np.mean(np.abs(erro), axis=0)

    # R² de uma saída constante pode ser indefinido.
    with np.errstate(divide="ignore", invalid="ignore"):
        r2_bins = r2_score(
            y,
            pred,
            multioutput="raw_values",
            force_finite=False
        )

    # Para fatores positivos: razão prevista/referência = 10^(erro log).
    if np.max(np.abs(erro_pos)) >= 300:
        raise RuntimeError(
            f"{nome}: erro log extremo; razão linear não calculada."
        )

    razao = np.power(10.0, erro_pos)
    erro_relativo_pct = 100.0 * np.abs(razao - 1.0)

    resumo = {
        "media_rmse_bins_codificado": float(np.mean(rmse_bins)),
        "media_mae_bins_codificado": float(np.mean(mae_bins)),
        "r2_medio_bins_finitos_codificado": (
            float(np.mean(r2_bins[np.isfinite(r2_bins)]))
            if np.isfinite(r2_bins).any() else None
        ),
        "bins_com_r2_indefinido": int((~np.isfinite(r2_bins)).sum()),
        "rmse_log_positivos": float(np.sqrt(np.mean(erro_pos ** 2))),
        "mae_log_positivos": float(np.mean(np.abs(erro_pos))),
        "erro_absoluto_log_mediana": float(np.median(np.abs(erro_pos))),
        "erro_absoluto_log_p95": float(np.quantile(np.abs(erro_pos), 0.95)),
        "erro_absoluto_log_p99": float(np.quantile(np.abs(erro_pos), 0.99)),
        "erro_relativo_pct_mediana_positivos": float(np.median(erro_relativo_pct)),
        "erro_relativo_pct_media_positivos": float(np.mean(erro_relativo_pct)),
        "erro_relativo_pct_p95_positivos": float(np.quantile(erro_relativo_pct, 0.95)),
        "razao_predito_referencia_mediana_positivos": float(np.median(razao)),
        "n_positivos": int(positivos.sum()),
        "n_zeros": int(zeros.sum()),
    }

    resumos[nome] = resumo

    for j, bin_nome in enumerate(bins):
        mask = positivos[:, j]
        e = erro[mask, j]

        linhas_bins.append({
            "modelo": nome,
            "bin": bin_nome,
            "coluna_original": fluxos[j],
            "n_amostras": len(ids),
            "n_positivos": int(mask.sum()),
            "n_zeros": int(zeros[:, j].sum()),
            "rmse_codificado": float(rmse_bins[j]),
            "mae_codificado": float(mae_bins[j]),
            "r2_codificado": (
                float(r2_bins[j]) if np.isfinite(r2_bins[j]) else None
            ),
            "rmse_log_positivos": (
                float(np.sqrt(np.mean(e ** 2))) if len(e) else None
            ),
            "mae_log_positivos": (
                float(np.mean(np.abs(e))) if len(e) else None
            ),
        })

    # Guarda os 20 maiores erros apenas entre referências positivas.
    magnitude = np.where(positivos, np.abs(erro), -1.0)
    quantidade = min(20, int(positivos.sum()))
    posicoes = np.argpartition(
        magnitude.ravel(), -quantidade
    )[-quantidade:]
    posicoes = posicoes[np.argsort(magnitude.ravel()[posicoes])[::-1]]

    for pos in posicoes:
        linha, coluna = np.unravel_index(pos, magnitude.shape)
        maiores_erros.append({
            "modelo": nome,
            "row_id": int(ids[linha]),
            "Z": float(x.iloc[linha]["Z"]),
            "E_in": float(x.iloc[linha]["E_in"]),
            "t": float(x.iloc[linha]["t"]),
            "bin": bins[coluna],
            "coluna_original": fluxos[coluna],
            "referencia_relativa": float(fisico[linha, coluna]),
            "referencia_log": float(y[linha, coluna]),
            "predicao_log": float(pred[linha, coluna]),
            "erro_absoluto_log": float(abs(erro[linha, coluna])),
        })

    print(
        f"{numero}/4 {nome} | "
        f"RMSE médio={resumo['media_rmse_bins_codificado']:.6f} | "
        f"decorrido={time.monotonic()-inicio_total:.0f}s",
        flush=True
    )

pd.DataFrame(linhas_bins).to_csv(
    saida / "metricas_por_bin.csv", index=False
)
pd.DataFrame(maiores_erros).to_csv(
    saida / "maiores_erros_positivos.csv", index=False
)

print("\n===== COMPARAÇÃO ESTATÍSTICA PAREADA =====", flush=True)

# Uma observação por espectro: MAE médio dos 30 valores codificados.
mae_ag = np.mean(np.abs(predicoes["autogluon"] - y), axis=1)
mae_mlp = np.mean(np.abs(predicoes["mlp"] - y), axis=1)
diferenca = mae_ag - mae_mlp

if np.all(diferenca == 0):
    estatistica = None
    valor_p = None
else:
    teste_w = wilcoxon(
        mae_ag,
        mae_mlp,
        alternative="two-sided",
        zero_method="wilcox"
    )
    estatistica = float(teste_w.statistic)
    valor_p = float(teste_w.pvalue)

pareado = {
    "metrica": "MAE por amostra, media dos 30 bins na escala codificada",
    "n_amostras": len(ids),
    "estatistica_wilcoxon": estatistica,
    "valor_p_bilateral": valor_p,
    "mediana_diferenca_autogluon_menos_mlp": float(np.median(diferenca)),
    "autogluon_mae_menor": int((diferenca < 0).sum()),
    "mlp_mae_menor": int((diferenca > 0).sum()),
    "empates": int((diferenca == 0).sum()),
    "ressalva": (
        "Amostras e bins podem ser dependentes; o teste nao prova "
        "causalidade nem validacao externa."
    ),
}

print(json.dumps(pareado, indent=2, ensure_ascii=False), flush=True)

print("\n===== MEDINDO INFERÊNCIA EM LOTE =====", flush=True)
print(
    "Dois percursos completos; os tempos excluem a criação dos objetos "
    "dos preditores, mas incluem as operações de predição da cadeia.",
    flush=True
)

preditores_ag = []
for i, nome in enumerate(bins, 1):
    if i == 1:
        caminho = base / "results/pilotos/autogluon_600s_pcwevCtR/modelo/bin_1"
    elif i == 2:
        caminho = base / "results/pilotos/complemento_bin2_5GHTYWJ6/modelo_bin_2"
    else:
        caminho = ag / "modelos" / nome
    preditores_ag.append(TabularPredictor.load(str(caminho)))

scaler_x = joblib.load(mlp / "scaler_x.joblib")
scaler_y = joblib.load(mlp / "scaler_y.joblib")
rede = tf.keras.models.load_model(
    continuacao / "modelo_continuado.keras",
    compile=False
)

def prever_autogluon(entradas, repetir):
    cadeia = entradas.copy()
    saidas = np.empty((len(entradas), 30), dtype=float)
    inicio = time.perf_counter()

    for j, nome in enumerate(bins):
        pred = np.asarray(
            preditores_ag[j].predict(cadeia),
            dtype=float
        )
        saidas[:, j] = pred
        cadeia[nome] = pred

        if repetir and ((j + 1) % 5 == 0 or j == 29):
            decorrido = time.perf_counter() - inicio
            restante = decorrido / (j + 1) * (30 - j - 1)
            print(
                f"AutoGluon: {j+1}/30 bins | "
                f"decorrido {decorrido:.1f}s | "
                f"restante estimado {restante:.1f}s",
                flush=True
            )

    return saidas

def prever_mlp(entradas):
    valores = scaler_x.transform(
        entradas.to_numpy(float)
    ).astype("float32")
    return scaler_y.inverse_transform(
        rede(valores, training=False).numpy()
    )

# Aquecimento curto, sem uso dos resultados para seleção.
aquecimento = x.iloc[:64].copy()
_ = prever_autogluon(aquecimento, False)
_ = prever_mlp(aquecimento)

tempos = {"autogluon": [], "mlp": []}

for repeticao in range(1, 3):
    print(f"\nRepetição {repeticao}/2", flush=True)

    inicio = time.perf_counter()
    pred_ag = prever_autogluon(x, True)
    tempo_ag = time.perf_counter() - inicio

    if not np.allclose(
        pred_ag, predicoes["autogluon"],
        rtol=1e-5, atol=2e-5
    ):
        raise RuntimeError(
            "AutoGluon: predição medida difere do arquivo salvo."
        )

    inicio = time.perf_counter()
    pred_mlp = prever_mlp(x)
    tempo_mlp = time.perf_counter() - inicio

    if not np.allclose(
        pred_mlp, predicoes["mlp"],
        rtol=1e-5, atol=2e-5
    ):
        raise RuntimeError(
            "MLP: predição medida difere do arquivo salvo."
        )

    tempos["autogluon"].append(tempo_ag)
    tempos["mlp"].append(tempo_mlp)

    print(
        f"AutoGluon: {tempo_ag:.3f}s | MLP: {tempo_mlp:.3f}s",
        flush=True
    )

tempos_resumo = {
    nome: {
        "tempos_lote_segundos": valores,
        "mediana_lote_segundos": float(np.median(valores)),
        "mediana_ms_por_amostra_em_lote": float(
            np.median(valores) * 1000 / len(ids)
        ),
    }
    for nome, valores in tempos.items()
}

relatorio = {
    "amostras_teste": len(ids),
    "resultados": resumos,
    "comparacao_pareada": pareado,
    "inferencia": tempos_resumo,
    "hashes_dados": {
        p.name: valor for p, valor in esperados.items()
    },
    "hashes_predicoes": hashes_predicoes,
    "versoes": {
        "python": platform.python_version(),
        "autogluon_core": autogluon.core.__version__,
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    },
    "observacoes": [
        "Nenhum modelo foi treinado nesta etapa.",
        "Os zeros foram identificados no arquivo de fatores relativos original.",
        "O erro relativo foi calculado apenas para referencias positivas.",
        "Erros relativos podem ser extremos para valores de referencia muito pequenos.",
        "O tempo por amostra e a divisao do tempo do lote pelo numero de amostras; nao e latencia de uma predicao isolada.",
        "Tempos dependem da carga compartilhada, do cache e do hardware durante a medicao.",
        "O teste nao e uma base externa independente e nao deve ser usado para nova selecao.",
        "Fluencia integral, buildup e SHAP nao foram calculados nesta etapa.",
    ],
    "tempo_total_segundos": time.monotonic() - inicio_total,
}

(saida / "resumo.json").write_text(
    json.dumps(json_seguro(relatorio), indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8"
)

print("\n===== ANÁLISES CONCLUÍDAS =====", flush=True)
print(json.dumps(json_seguro(relatorio), indent=2, ensure_ascii=False), flush=True)
print(f"\nArquivos: {saida}", flush=True)
