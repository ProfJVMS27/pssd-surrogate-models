import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import tensorflow as tf


project, search, out = map(Path, sys.argv[1:4])

data_path = project / "data" / "Usable_Data.csv"
split_path = project / "results" / "split_seed42" / "splits.csv"

expected_data = (
    "0a47a0c2dd3adff1f3b0b697fc85905edfc7836bd1716ab658b11f1c60532ef6"
)
expected_split = (
    "68a2aca5e0f21131baf1242e3812fa6eb1bc25fa55ded6fd2b5115ecfe1e409a"
)

features = ["Z", "E_in", "t"]
targets = [f"bin_{i}" for i in range(1, 31)]
extra_epochs = 200
patience = 20


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


if sha256(data_path) != expected_data:
    raise RuntimeError("Hash inesperado dos dados.")

if sha256(split_path) != expected_split:
    raise RuntimeError("Hash inesperado das partições.")

summary = json.loads(
    (search / "resumo.json").read_text(encoding="utf-8")
)

if summary["complete_trials"] != 30 or summary["test_used"] is not False:
    raise RuntimeError("Resumo da busca não corresponde ao esperado.")

checkpoint = search / summary["checkpoint"]
if not checkpoint.is_file():
    raise RuntimeError("Checkpoint da melhor tentativa não encontrado.")

storage = "sqlite:///" + (search / "optuna.sqlite3").resolve().as_posix()
study = optuna.load_study(study_name="pssd_mlp", storage=storage)

complete = [
    t for t in study.trials
    if t.state == optuna.trial.TrialState.COMPLETE
]

if len(complete) != 30 or study.best_trial.number != summary["best_trial"]:
    raise RuntimeError("Banco Optuna e resumo da busca não correspondem.")

print("===== RESUMO DA BUSCA OPTUNA =====", flush=True)

for start in (0, 10, 20):
    group = complete[start:start + 10]
    best = min(group, key=lambda trial: trial.value)
    print(
        f"Tentativas concluídas {start + 1}–{start + len(group)}: "
        f"melhor RMSE={best.value:.6f} "
        f"(tentativa {best.number})",
        flush=True,
    )

print(
    f"Melhor geral: tentativa {study.best_trial.number}; "
    f"RMSE={study.best_value:.6f}; "
    f"melhor época={summary['best_epoch']}",
    flush=True,
)

data = pd.read_csv(data_path)
split = pd.read_csv(split_path)

if list(data.columns) != features + targets:
    raise RuntimeError("Colunas inesperadas.")

if len(data) != 32384 or len(split) != len(data):
    raise RuntimeError("Quantidade inesperada de amostras.")

if not np.array_equal(split["row_id"].to_numpy(), np.arange(len(data))):
    raise RuntimeError("IDs das partições inválidos.")

if not np.allclose(
    data[features].to_numpy(dtype=float),
    split[features].to_numpy(dtype=float),
    rtol=0,
    atol=1e-12,
):
    raise RuntimeError("Chaves físicas não correspondem.")

counts = split["split"].value_counts().to_dict()
if counts != {"train": 20725, "validation": 5182, "test": 6477}:
    raise RuntimeError(f"Partições inesperadas: {counts}")

train_ids = split.loc[split["split"] == "train", "row_id"].to_numpy()
val_ids = split.loc[split["split"] == "validation", "row_id"].to_numpy()

x_train_raw = data.loc[train_ids, features].to_numpy(dtype=float)
y_train_raw = data.loc[train_ids, targets].to_numpy(dtype=float)
x_val_raw = data.loc[val_ids, features].to_numpy(dtype=float)
y_val = data.loc[val_ids, targets].to_numpy(dtype=float)

x_scaler = joblib.load(search / "scaler_x.joblib")
y_scaler = joblib.load(search / "scaler_y.joblib")

x_train = x_scaler.transform(x_train_raw).astype("float32")
y_train = y_scaler.transform(y_train_raw).astype("float32")
x_val = x_scaler.transform(x_val_raw).astype("float32")

model = tf.keras.models.load_model(checkpoint)

def evaluate(current_model):
    scaled = current_model(x_val, training=False).numpy()
    prediction = y_scaler.inverse_transform(scaled)

    if not np.isfinite(prediction).all():
        raise RuntimeError("Predições não finitas.")

    rmse_bins = np.sqrt(np.mean((prediction - y_val) ** 2, axis=0))
    return float(np.mean(rmse_bins)), prediction


initial_score, initial_prediction = evaluate(model)

if not np.isclose(
    initial_score,
    float(summary["best_value"]),
    rtol=1e-5,
    atol=1e-6,
):
    raise RuntimeError("Checkpoint não reproduziu o RMSE da busca.")

# Preserva uma cópia do ponto de partida.
shutil.copy2(checkpoint, out / "modelo_inicial.keras")

candidate_path = out / "modelo_continuado.keras"
started = time.monotonic()


class MetricAndProgress(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_started = time.monotonic()

    def on_epoch_end(self, epoch, logs=None):
        score, _ = evaluate(self.model)
        logs["val_rmse_codificado"] = score

        elapsed = time.monotonic() - started
        epoch_time = time.monotonic() - self.epoch_started
        remaining = elapsed / (epoch + 1) * (extra_epochs - epoch - 1)

        print(
            f"Época adicional {epoch + 1}/{extra_epochs} | "
            f"RMSE={score:.6f} | "
            f"época={epoch_time:.1f}s | "
            f"decorrido={elapsed:.1f}s | "
            f"restante máximo estimado={remaining:.1f}s "
            f"(pode parar antes)",
            flush=True,
        )


callbacks = [
    MetricAndProgress(),
    tf.keras.callbacks.ModelCheckpoint(
        str(candidate_path),
        monitor="val_rmse_codificado",
        mode="min",
        save_best_only=True,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_rmse_codificado",
        mode="min",
        patience=patience,
        restore_best_weights=True,
    ),
]

batch_size = int(summary["best_params"]["batch_size"])

print("\n===== CONTINUANDO A MELHOR MLP =====", flush=True)
print(f"RMSE inicial: {initial_score:.6f}", flush=True)

history = model.fit(
    x_train,
    y_train,
    epochs=extra_epochs,
    batch_size=batch_size,
    verbose=0,
    callbacks=callbacks,
)

pd.DataFrame(history.history).to_csv(
    out / "historico_continuacao.csv", index=False
)

continued = tf.keras.models.load_model(candidate_path)
continued_score, continued_prediction = evaluate(continued)

if continued_score < initial_score:
    selected_name = candidate_path.name
    selected_score = continued_score
    selected_prediction = continued_prediction
    additional_best_epoch = int(
        np.argmin(history.history["val_rmse_codificado"]) + 1
    )
else:
    selected_name = "modelo_inicial.keras"
    selected_score = initial_score
    selected_prediction = initial_prediction
    additional_best_epoch = 0

prediction_table = pd.DataFrame(selected_prediction, columns=targets)
prediction_table.insert(0, "row_id", val_ids)
prediction_table.to_csv(out / "predicoes_validacao.csv", index=False)

report = {
    "tentativa_original": summary["best_trial"],
    "epoca_original": summary["best_epoch"],
    "rmse_inicial_validacao": initial_score,
    "rmse_melhor_continuacao_validacao": continued_score,
    "modelo_selecionado": selected_name,
    "rmse_selecionado_validacao": selected_score,
    "melhor_epoca_adicional": additional_best_epoch,
    "epocas_adicionais_executadas": len(history.history["loss"]),
    "limite_epocas_adicionais": extra_epochs,
    "patience": patience,
    "tempo_segundos": time.monotonic() - started,
    "teste_avaliado": False,
    "checkpoint_original_sha256": sha256(checkpoint),
    "observacoes": [
        "A seleção usa validação e pode ser otimista.",
        "Esta etapa continua apenas o melhor modelo da busca.",
        "A sequência de minibatches após a retomada pode diferir de um treinamento ininterrupto.",
    ],
}

(out / "resumo.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)

print("\n===== RESUMO =====", flush=True)
print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
print(f"\nArquivos: {out}", flush=True)
