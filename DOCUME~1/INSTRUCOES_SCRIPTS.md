# Scripts: instruções e limites

Os scripts `verificar_pacote.py`, `auditar_dados.py`, `gerar_particoes.py`, `figuras_fluencia.py` e `figuras_buildup.py` localizam a pasta do repositório a partir da própria localização do arquivo. `auditar_dados.py` e `gerar_particoes.py` aceitam a pasta `dados/` ou a antiga `data/`. O verificador, a auditoria dos dados e as rotinas das figuras foram executados numa cópia da estrutura deste pacote. As partições recriadas com semente 42 coincidiram com as arquivadas em todas as 32.384 linhas; o hash do CSV gerado diferiu, embora os valores lidos coincidam, portanto use `dados/splits.csv` arquivado quando for exigido o hash original.

Exemplos executados a partir da raiz do repositório:

```bash
python scripts/verificar_pacote.py
python scripts/auditar_dados.py
python scripts/gerar_particoes.py --output particoes_recriadas --seed 42
python scripts/figuras_fluencia.py
python scripts/figuras_buildup.py
```

`analises_permutacao_pdp.py`, `analises_complementares_pssd.py` e `analises_unificadas.py` aceitam `--base`/`--saida` ou variáveis de ambiente, mas **esperam a estrutura específica das campanhas originais** sob essa base, inclusive modelos e escaladores. Não basta indicar a raiz deste repositório: os 30 modelos AutoGluon não estão presentes e os subcaminhos e identificadores das execuções são fixos. Esses scripts estão preservados para rastreabilidade; não se afirma que funcionam em qualquer estrutura sem adaptação.

Para a inferência da cadeia, `prever_autogluon.py` recebe `--modelos`, `--entrada` e `--saida`, sem depender dos diretórios pessoais do autor. Ele procura `bin_1` a `bin_30` dentro da pasta de modelos, aceita um CSV com `Z`, `E_in`, `t` e grava as previsões codificadas. No Linux original, foi testado com os 30 modelos reais e 512 observações: a diferença máxima em relação às previsões salvas foi 2,3842e-7. Isso não comprova compatibilidade com qualquer plataforma. Os scripts históricos de análise não foram substituídos por esse adaptador.

`scripts/campanhas/` e `campanha_mlp_v1.py` são as rotinas históricas das campanhas; consulte seus parâmetros e arquivos de configuração antes de executá-las. `piloto_compatibilidade.py` é um diagnóstico histórico e não é um passo necessário para avaliar os resultados publicados. Rotinas locais de recuperação e transferência não integram esta seleção pública. A auditoria física e a reconciliação histórica dependem de arquivos adicionais e de caminhos da organização original; seus resultados estão em `documentacao/`.

Os modelos AutoGluon estão disponíveis em https://doi.org/10.5281/zenodo.24812411. A validação completa das campanhas em ambiente novo ainda não foi realizada.
