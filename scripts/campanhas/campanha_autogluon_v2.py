import os

# Aplicado também quando o script for retomado diretamente.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import hashlib
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import autogluon.core
import numpy as np
import pandas as pd
import sklearn
from autogluon.tabular import TabularPredictor


project, pilot, out = map(Path, sys.argv[1:4])

sys.path.insert(0, str(project / "scripts"))
from progresso_pssd import Progress


DATA_HASH = (
    "0a47a0c2dd3adff1f3b0b697fc85905edfc7836bd1716ab658b11f1c60532ef6"
)
SPLIT_HASH = (
    "68a2aca5e0f21131baf1242e3812fa6eb1bc25fa55ded6fd2b5115ecfe1e409a"
)

FEATURES = ["Z", "E_in", "t"]
BINS = [f"bin_{i}" for i in range(1, 31)]
EXPECTED_MODELS = [
    "LightGBMXT",
    "LightGBM",
    "LightGBMLarge",
    "RandomForestMSE",
    "CatBoost",
    "ExtraTreesMSE",
    "NeuralNetFastAI",
    "XGBoost",
    "NeuralNetTorch",
    "WeightedEnsemble_L2",
]

BUDGET = 600
MIN_FREE = 12 * 1024**3

data_path = project / "data" / "Usable_Data.csv"
split_path = project / "results" / "split_seed42" / "splits.csv"
pilot_config_path = pilot / "config.json"
pilot_summary_path = pilot / "resumo.json"
pilot_predictions_path = pilot / "previsoes_bin_1.npz"
pilot_model_path = pilot / "modelo" / "bin_1"
state_path = out / "estado_cadeia.npz"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def save_state(train_ids, val_ids, train_pred, val_pred, records):
    temp = out / "estado_cadeia.npz.tmp"

    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            train_ids=train_ids,
            validation_ids=val_ids,
            train_predictions=train_pred,
            validation_predictions=val_pred,
            records_json=np.asarray(
                json.dumps(records, ensure_ascii=False)
            ),
        )
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temp, state_path)


if sha256(data_path) != DATA_HASH:
    raise RuntimeError("Hash inesperado dos dados.")

if sha256(split_path) != SPLIT_HASH:
    raise RuntimeError("Hash inesperado das partições.")

pilot_config = json.loads(
    pilot_config_path.read_text(encoding="utf-8")
)
pilot_summary = json.loads(
    pilot_summary_path.read_text(encoding="utf-8")
)

if pilot_summary.get("teste_avaliado") is not False:
    raise RuntimeError("O piloto não confirma a reserva do teste.")

if pilot_summary.get("modelos_esperados_ausentes"):
    raise RuntimeError("Há modelos ausentes no piloto do bin 1.")

if pilot_summary.get("portofolio_padrao_presente") is not True:
    raise RuntimeError("O piloto não confirmou o portfólio padrão.")

if pilot_config.get("limite_ajuste_segundos") != BUDGET:
    raise RuntimeError("O orçamento do piloto é diferente.")

if pilot_config.get("dados_sha256") != DATA_HASH:
    raise RuntimeError("O piloto usou dados diferentes.")

if pilot_config.get("particoes_sha256") != SPLIT_HASH:
    raise RuntimeError("O piloto usou partições diferentes.")

if sha256(pilot_predictions_path) != pilot_summary["previsoes_sha256"]:
    raise RuntimeError("As predições salvas do piloto foram alteradas.")

versions = {
    "python": platform.python_version(),
    "autogluon_core": autogluon.core.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit_learn": sklearn.__version__,
}

config = {
    "dados_sha256": DATA_HASH,
    "particoes_sha256": SPLIT_HASH,
    "script_sha256": sha256(Path(__file__)),
    "piloto_config_sha256": sha256(pilot_config_path),
    "piloto_resumo_sha256": sha256(pilot_summary_path),
    "piloto_previsoes_sha256": sha256(pilot_predictions_path),
    "piloto_predictor_sha256": sha256(
        pilot_model_path / "predictor.pkl"
    ),
    "limite_ajuste_segundos_por_bin": BUDGET,
    "preset": "medium_quality",
    "hyperparameters": "default",
    "cpus": 4,
    "gpus": 0,
    "variantes_esperadas": EXPECTED_MODELS,
    "versoes": versions,
    "teste_avaliado": False,
}

config_path = out / "config.json"

if config_path.exists():
    previous = json.loads(config_path.read_text(encoding="utf-8"))
    if previous != config:
        raise RuntimeError(
            "Configuração, arquivos ou versões mudaram. "
            "Não é seguro retomar automaticamente."
        )
else:
    atomic_json(config_path, config)

data = pd.read_csv(data_path)
split = pd.read_csv(split_path)

if list(data.columns) != FEATURES + BINS:
    raise RuntimeError("Colunas inesperadas.")

if len(data) != 32384 or len(split) != len(data):
    raise RuntimeError("Quantidade inesperada de amostras.")

if not np.array_equal(split["row_id"].to_numpy(), np.arange(len(data))):
    raise RuntimeError("IDs das partições inválidos.")

if not np.allclose(
    data[FEATURES].to_numpy(dtype=float),
    split[FEATURES].to_numpy(dtype=float),
    rtol=0,
    atol=1e-12,
):
    raise RuntimeError("Chaves físicas divergentes.")

if split["split"].value_counts().to_dict() != {
    "train": 20725,
    "validation": 5182,
    "test": 6477,
}:
    raise RuntimeError("Contagens das partições divergentes.")

train_ids = split.loc[
    split["split"] == "train", "row_id"
].to_numpy()

val_ids = split.loc[
    split["split"] == "validation", "row_id"
].to_numpy()

train = data.loc[train_ids].reset_index(drop=True)
validation = data.loc[val_ids].reset_index(drop=True)

if state_path.is_file():
    print("===== RETOMANDO ESTADO SALVO =====", flush=True)

    with np.load(state_path, allow_pickle=False) as state:
        state_train_ids = state["train_ids"]
        state_val_ids = state["validation_ids"]
        train_predictions = state["train_predictions"]
        val_predictions = state["validation_predictions"]
        records = json.loads(str(state["records_json"].item()))

    if not np.array_equal(state_train_ids, train_ids):
        raise RuntimeError("IDs de treino do estado divergentes.")

    if not np.array_equal(state_val_ids, val_ids):
        raise RuntimeError("IDs de validação do estado divergentes.")

else:
    print("===== CONFERINDO E APROVEITANDO O BIN 1 =====", flush=True)

    with np.load(pilot_predictions_path, allow_pickle=False) as saved:
        saved_train_ids = saved["train_ids"]
        saved_val_ids = saved["validation_ids"]
        pred_train = saved["train_predictions"]
        pred_val = saved["validation_predictions"]

    if not np.array_equal(saved_train_ids, train_ids):
        raise RuntimeError("IDs de treino do piloto divergentes.")

    if not np.array_equal(saved_val_ids, val_ids):
        raise RuntimeError("IDs de validação do piloto divergentes.")

    if pred_train.shape != (len(train_ids),):
        raise RuntimeError("Formato inesperado das previsões de treino.")

    if pred_val.shape != (len(val_ids),):
        raise RuntimeError("Formato inesperado das previsões de validação.")

    predictor = TabularPredictor.load(str(pilot_model_path))

    if any(name not in predictor.model_names() for name in EXPECTED_MODELS):
        raise RuntimeError("Modelo do piloto não contém todas as variantes.")

    check = np.asarray(
        predictor.predict(validation[FEATURES].iloc[:20]),
        dtype=float,
    )

    if not np.allclose(check, pred_val[:20], rtol=1e-6, atol=1e-7):
        raise RuntimeError("Modelo do piloto diverge das previsões salvas.")

    truth = validation["bin_1"].to_numpy(dtype=float)
    rmse = float(np.sqrt(np.mean((pred_val - truth) ** 2)))

    if not np.isclose(
        rmse,
        pilot_summary["rmse_validacao_codificado"],
        rtol=1e-6,
        atol=1e-7,
    ):
        raise RuntimeError("RMSE do piloto diverge do resumo.")

    train_predictions = pred_train.reshape(-1, 1)
    val_predictions = pred_val.reshape(-1, 1)

    records = [
        {
            "bin": "bin_1",
            "origem": "piloto_600s",
            "pasta_modelo": str(pilot_model_path),
            "rmse_validacao_codificado": rmse,
            "modelos_treinados": predictor.model_names(),
            "variantes_ausentes": [],
        }
    ]

    save_state(
        train_ids,
        val_ids,
        train_predictions,
        val_predictions,
        records,
    )

done = len(records)

if not 1 <= done <= 30:
    raise RuntimeError("Quantidade inválida de bins no estado.")

if [record["bin"] for record in records] != BINS[:done]:
    raise RuntimeError("Sequência de bins no estado é inválida.")

if train_predictions.shape != (len(train_ids), done):
    raise RuntimeError("Formato inválido das previsões de treino.")

if val_predictions.shape != (len(val_ids), done):
    raise RuntimeError("Formato inválido das previsões de validação.")

if not np.isfinite(train_predictions).all():
    raise RuntimeError("Previsões de treino não finitas no estado.")

if not np.isfinite(val_predictions).all():
    raise RuntimeError("Previsões de validação não finitas no estado.")

train_chain = train[FEATURES].copy()
val_chain = validation[FEATURES].copy()

for i, label in enumerate(BINS[:done]):
    train_chain[label] = train_predictions[:, i]
    val_chain[label] = val_predictions[:, i]

remaining = BINS[done:]

print(
    f"Bins concluídos: {done}/30. Restantes: {len(remaining)}.",
    flush=True,
)

if remaining:
    with Progress(
        "autogluon-completo",
        len(remaining),
        out / "progresso.jsonl",
        interval=30,
    ) as progress:

        for label in remaining:
            free = shutil.disk_usage(out).free

            if free < MIN_FREE:
                raise RuntimeError(
                    "Menos de 12 GiB livres antes do próximo bin. "
                    "O estado anterior foi preservado."
                )

            model_path = out / "modelos" / label

            if model_path.exists():
                raise RuntimeError(
                    f"Existe uma pasta não concluída para {label}: "
                    f"{model_path}. Não será substituída automaticamente."
                )

            progress.begin(label)
            bin_started = time.monotonic()

            train_frame = train_chain.copy()
            train_frame[label] = train[label].to_numpy()

            val_frame = val_chain.copy()
            val_frame[label] = validation[label].to_numpy()

            predictor = TabularPredictor(
                label=label,
                problem_type="regression",
                eval_metric="rmse",
                path=str(model_path),
                verbosity=2,
            )

            predictor.fit(
                train_data=train_frame,
                tuning_data=val_frame,
                presets="medium_quality",
                hyperparameters="default",
                time_limit=BUDGET,
                num_cpus=4,
                num_gpus=0,
            )

            names = predictor.model_names()
            missing = [name for name in EXPECTED_MODELS if name not in names]
            complemento_lightgbm_large = False

            if missing == ["LightGBMLarge"]:
                print(
                    f"{label}: treinando LightGBMLarge com "
                    f"até 300s suplementares.",
                    flush=True,
                )

                large_config = {
                    "GBM": [
                        {
                            "learning_rate": 0.03,
                            "num_leaves": 128,
                            "feature_fraction": 0.9,
                            "min_data_in_leaf": 3,
                            "ag_args": {
                                "name_suffix": "Large",
                                "priority": 0,
                                "hyperparameter_tune_kwargs": None,
                            },
                        }
                    ]
                }

                predictor.fit_extra(
                    hyperparameters=large_config,
                    time_limit=300,
                    fit_weighted_ensemble=True,
                    num_cpus=4,
                    num_gpus=0,
                )

                complemento_lightgbm_large = True
                names = predictor.model_names()
                missing = [
                    name for name in EXPECTED_MODELS
                    if name not in names
                ]

            if missing:
                atomic_json(
                    out / f"{label}_variantes_ausentes.json",
                    {
                        "bin": label,
                        "modelos_treinados": names,
                        "variantes_ausentes": missing,
                        "teste_avaliado": False,
                    },
                )
                raise RuntimeError(
                    f"{label}: variantes ausentes: {missing}. "
                    "A campanha foi interrompida para análise."
                )

            pred_train = np.asarray(
                predictor.predict(train_chain),
                dtype=float,
            )
            pred_val = np.asarray(
                predictor.predict(val_chain),
                dtype=float,
            )

            if not np.isfinite(pred_train).all():
                raise RuntimeError(f"Predições de treino não finitas: {label}")

            if not np.isfinite(pred_val).all():
                raise RuntimeError(
                    f"Predições de validação não finitas: {label}"
                )

            reloaded = TabularPredictor.load(str(model_path))
            check = np.asarray(
                reloaded.predict(val_chain.iloc[:20]),
                dtype=float,
            )

            if not np.allclose(
                check,
                pred_val[:20],
                rtol=1e-6,
                atol=1e-7,
            ):
                raise RuntimeError(f"Falha na recarga: {label}")

            truth = validation[label].to_numpy(dtype=float)
            rmse = float(np.sqrt(np.mean((pred_val - truth) ** 2)))

            records.append(
                {
                    "bin": label,
                    "origem": "campanha",
                    "complemento_lightgbm_large": complemento_lightgbm_large,
                    "orcamento_suplementar_segundos": 300 if complemento_lightgbm_large else 0,
                    "pasta_modelo": str(model_path),
                    "tempo_total_segundos": (
                        time.monotonic() - bin_started
                    ),
                    "rmse_validacao_codificado": rmse,
                    "melhor_modelo": predictor.model_best,
                    "modelos_treinados": names,
                    "variantes_ausentes": [],
                }
            )

            train_predictions = np.column_stack(
                [train_predictions, pred_train]
            )
            val_predictions = np.column_stack(
                [val_predictions, pred_val]
            )

            train_chain[label] = pred_train
            val_chain[label] = pred_val

            # Um único arquivo contém as previsões e os registros da cadeia.
            save_state(
                train_ids,
                val_ids,
                train_predictions,
                val_predictions,
                records,
            )

            atomic_json(out / "resultados_parciais.json", records)

            print(
                f"{label}: concluído | RMSE={rmse:.6f} | "
                f"todas as variantes presentes | "
                f"estado salvo ({len(records)}/30)",
                flush=True,
            )

            progress.finish()

if len(records) != 30:
    raise RuntimeError("A cadeia não contém 30 bins.")

predictions = pd.DataFrame(val_predictions, columns=BINS)
predictions.insert(0, "row_id", val_ids)
predictions.to_csv(out / "predicoes_validacao.csv", index=False)

report = {
    "bins_concluidos": len(records),
    "media_rmse_bins_validacao_codificada": float(
        np.mean([r["rmse_validacao_codificado"] for r in records])
    ),
    "resultados_por_bin": records,
    "teste_avaliado": False,
    "observacoes": [
        "O bin 1 está armazenado na pasta do piloto de 600s.",
        "A validação participa do ajuste interno; o resultado é preliminar.",
        "As previsões anteriores de treino são feitas nas próprias amostras de ajuste.",
        "A presença das variantes não garante busca exaustiva.",
    ],
}

atomic_json(out / "resumo.json", report)

print("\n===== RESUMO FINAL =====", flush=True)
print(
    json.dumps(
        {
            "bins_concluidos": report["bins_concluidos"],
            "media_rmse_bins_validacao_codificada": (
                report["media_rmse_bins_validacao_codificada"]
            ),
            "teste_avaliado": False,
            "pasta": str(out),
        },
        indent=2,
        ensure_ascii=False,
    ),
    flush=True,
)
