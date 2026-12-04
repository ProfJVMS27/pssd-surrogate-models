# Photon Shielding Spectra: software and analysis materials

This directory stages materials associated with a comparison of an AutoGluon chain and an Optuna-optimized multilayer perceptron on the Photon Shielding Spectra Dataset (PSSD). The 30 trained AutoGluon predictors are published separately at https://doi.org/10.5281/zenodo.24812411.

## Contents

- `dados/`: input CSVs, the uncollided-fluence table and observation-level partition identifiers.
- `scripts/`: recovered reconstruction and analysis scripts. Historical campaign scripts require the original campaign layout; portable verification and inference tools are described below.
- `resultados/`: predictions, metrics, interpretability results and manifest records.
- `figuras/`: selected figures prepared from the reconstructed results.
- `resultados/historico_treinamento_mlp/`: training histories and Optuna trial table extracted from the historical transfer archive.
- `documentacao/`: provenance, physical reconciliation and publication instructions.

## Data provenance and limitations

The input dataset is PSSD, published by Chen and colleagues. The official dataset record is https://doi.org/10.6084/m9.figshare.28930319 and specifies CC0 at the time of review; give appropriate attribution and check the record for the version used. The original PSSD software license is MIT and must accompany redistributed original code. Original code developed for this study is distributed under the MIT license in `LICENSE`; third-party material retains its respective copyright and license. The license for the code does not automatically specify terms for trained models or other third-party content.

The model comparison uses 32,384 observations and a 20,725/5,182/6,477 train/validation/test split. The dataset had previously been examined; the test partition is not a separate external dataset. The target sentinel `-5` encodes reference zeros; positive values are transformed with `log10`. AutoGluon used the completed `medium_quality` campaign. The MLP recovered from older work is not the main comparison model.

The trained MLP, its two scalers, and the two interpretable baseline models are included in `modelos/`. The 30 AutoGluon predictors are **not included in this directory**; obtain their archives and checksum manifest from https://doi.org/10.5281/zenodo.24812411. Some experimental scripts and older results remain included for provenance and are not the final comparison; distinguish them before publishing. Full training and inference have not yet been tested end-to-end on a clean machine.

## Verify the archived predictions

With Python, NumPy and pandas installed, run `python scripts/verificar_pacote.py` from any working directory. It checks the SHA-256 hashes of the input data and split, verifies the test observation IDs, and recomputes the mean of the 30 encoded-scale RMSEs for all four models from the saved predictions. This validation does not load or validate the trained models. The verification was run successfully on the files received on Windows. For the two integral-figure routines, `python scripts/figuras_fluencia.py` and `python scripts/figuras_buildup.py` read `resultados/grandezas_por_amostra.csv` and write to `figuras/`; they require NumPy, pandas and matplotlib.

The Ridge and GAM--Ridge artifacts were loaded with scikit-learn 1.7.2 and reproduced the saved test predictions to within $7\times10^{-15}$ absolute difference. The MLP artifact and scalers were checked against the transfer manifest, but TensorFlow was not installed in that Windows environment, so a fresh local MLP inference check was not performed there. The prior Linux campaign did reproduce its validation predictions before test evaluation.

`scripts/prever_autogluon.py` accepts an explicit directory containing subdirectories `bin_1` through `bin_30` and input/output CSV paths. Example: `python scripts/prever_autogluon.py --modelos CAMINHO_MODELOS --entrada entradas.csv --saida previsoes.csv`. Inputs require columns `Z`, `E_in` and `t`; predictions are returned in the encoded target scale. On the original Linux environment, the wrapper was tested on 512 test observations with all 30 trained predictors; the maximum absolute difference from saved predictions was 2.3842e-7. This verifies the wrapper in that environment, not portability to every platform or an independent external evaluation. The historical experiment scripts remain available as executed and require their documented campaign layout. Load serialized models only from trusted sources.

The 30-group fluence and relative-sum calculations inherit the source normalization and energy coverage of the PSSD data. The interpretation of the relative sum as a restricted-range fluence buildup factor relies on the documented physical setup and treatment of the uncollided contribution; the original RMC tally input was not obtained.

## Provenance of the public selection

The original transfer archive was retained locally and excluded from this public selection because it contained machine-specific paths and logs. Its SHA-256 was `e25e5339ba0d68209255fdfa15cbec29274cbcd6e1f6a4aa3b655be5c88ac16e`. The MLP history CSV files were extracted without changing their contents. Historical campaign scripts record the executed methodology and require the original campaign layout and additional artifacts; they are not turnkey reproduction scripts. Full training and inference have not been independently reproduced end-to-end in a clean environment.
