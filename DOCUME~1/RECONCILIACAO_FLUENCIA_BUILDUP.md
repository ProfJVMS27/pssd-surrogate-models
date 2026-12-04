# Reconciliação das análises de fluência e buildup

## Conclusão

Os valores históricos do DOCX e o índice ponderado da reconstrução atual são calculados por fórmulas diferentes e em amostras diferentes. Não há uma substituição numérica direta entre o R² histórico de 0,9998 e o R² atual de 0,4406. A origem dos números históricos foi reproduzida a partir dos arquivos recuperados.

## O que o cálculo histórico fez

O script recuperado `Fase 3 - Análise Estatística da fluência (PSSD).py` lê `Usable_Data.csv` e aplica a função `exp(y)` aos 30 valores codificados, integrando o resultado por trapézios na grade de energia do arquivo `bridge_output/config.json`. Contudo, os valores positivos foram codificados como `y = log10(r)`, de modo que a inversão da codificação é `10**y`, e não `exp(y)`. Para zeros de referência, `y=-5` é um marcador; tampouco pode ser invertido como se fosse logaritmo físico.

A grade de energia usada no `config.json` recuperado é **não uniforme** e reproduz o CSV histórico: a diferença absoluta máxima entre a referência reconstruída e `fluence_total_raw_data.csv` foi aproximadamente 2,3e-13. Portanto, a correção necessária é distinguir a equação linear escrita no DOCX da grade não uniforme efetivamente usada nesse cálculo; não afirmar que esse script específico usou `linspace`.

O arquivo histórico de fluência contém 6.477 linhas. Nele, a métrica AutoGluon reproduz o DOCX: R² = 0,7062643, RMSE = 44,2487 e mediana do erro percentual = 0,1111%. A grandeza, porém, deriva da fórmula histórica descrita acima e não foi estabelecida como fluência física absoluta.

O script histórico de buildup divide a grandeza anterior por `exp(-t)` e filtra `exp(-t)>1e-12`. Com os 16 valores discretos de espessura da base, o filtro remove as amostras em 30, 35 e 40 MFP: 1.209 das 6.477 linhas. O arquivo `fluence_buildup_data.csv` tem 5.268 linhas e reproduz R² = 0,9998053 para AutoGluon e 0,9934148 para MLP. Isso explica a procedência dos R² arredondados da Tabela 4 do DOCX, sem validar a fórmula física.

## Inconsistência entre média e mediana no DOCX

No CSV histórico filtrado, os erros percentuais absolutos do AutoGluon têm **média de 0,4441%** e **mediana de 0,0932%**. Para a MLP, a média é 6,1654% e a mediana é 5,4206%. Os valores 0,44% e 6,17% do DOCX correspondem às **médias**, apesar de a Tabela 4 e o resumo os chamarem de medianas. Não reutilizar essa identificação.

## O que a análise atual fez

Os fatores relativos de referência foram obtidos do arquivo anterior à transformação logarítmica. Para as previsões, foi aplicada a inversão `10**y_hat`, sem utilizar os zeros verdadeiros para mascarar as saídas do modelo. Os valores previstos próximos ao marcador de zero podem, portanto, produzir uma pequena contribuição não nula.

- A soma de fluência nos 30 grupos foi reconstruída como `phi_unc * sum(r_j)`, usando a fluência não colidida recuperada e a normalização do PSSD. A identidade dos 30 grupos e o tratamento da componente não colidida precisam continuar explícitos ao interpretar a grandeza.
- O índice ponderado atual foi calculado pela regra do script PSSD recuperado `10. EBFs_generation.py`: soma dos fatores relativos ponderados por coeficientes de resposta, dividida pelo coeficiente na energia incidente. A regra foi reproduzida contra o `EBF_data.csv` recuperado; a grandeza e procedência dos coeficientes requerem confirmação. Ele não é a mesma expressão que o buildup histórico do DOCX.
- No teste atual completo de 6.477 amostras, o índice ponderado do AutoGluon tem R² = 0,4406395; a soma reconstruída de fluência nos 30 grupos tem R² = 0,98133. No subconjunto atual com t <= 25 MFP, o índice ponderado tem R² = 0,8305754. Esse recorte é descritivo, não uma nova seleção de modelo ou justificativa para omitir espessuras maiores.

O teste histórico de fluência e o teste atual têm 6.477 amostras cada, mas somente 1.305 chaves físicas em comum. Entre o arquivo histórico de buildup filtrado e o teste atual há 1.079 chaves em comum. Assim, mesmo sob uma fórmula comum, a comparação exigiria alinhar as observações e as previsões. O histórico e a reconstrução também usam modelos diferentes.

## Decisão editorial

Retirar do manuscrito os números históricos de fluência/buildup como resultados atuais e corrigir a descrição da escala logarítmica, da grade e da normalização. Não identificar o índice ponderado atual como fator de buildup de fluência sem verificar os coeficientes e a contribuição não colidida. O resumo e as tabelas do artigo devem distinguir média de mediana e informar o conjunto de espessuras efetivamente avaliado. Os resultados da reconstrução podem ser reportados com essas ressalvas, sem afirmar que a diferença de R² decorre de uma única causa.

## Reprodução

Execute `reconciliar_formulas_pssd.py` no ambiente Python com NumPy, pandas e scikit-learn. Os hashes e métricas estão em `reconciliacao_formulas_resultados.json`; os arquivos históricos analisados estão em `entradas_historicas`, e os resultados atuais, em `resultados_complementares`.

## Atualização: componente não colidida e escopo

O artigo de Chen et al. descreve uma fonte isotrópica central em meio esférico aproximadamente infinito e uma resposta formada por componentes não colididas e espalhadas (https://pmc.ncbi.nlm.nih.gov/articles/PMC12391441/). No pipeline recuperado, `2. data_extraction.py` extrai os primeiros 30 grupos do tally de fluência, sem subtração explícita da componente não colidida; `5. calculate_uncollided.py` calcula a fluência não colidida, e `6. get_factors_versus_uncollided.py` normaliza por ela. A conferência numérica dos 32.384 espectros reproduziu essa normalização com erro relativo máximo de 9,93e-13. Na energia incidente, o fator relativo é maior que 1 em todos os registros. Essas evidências sustentam a inclusão da componente direta, mas não equivalem a inspecionar a configuração original do tally RMC.

Assim, a soma dos 30 fatores é interpretada como buildup de fluência restrito aos grupos disponíveis, sob essa condição; a fluência correspondente é o produto dessa soma pela fluência não colidida. Não se deve apresentar a soma como resultado para todo o espectro sem verificar a contribuição dos demais grupos. No teste, R² e mediana de erro relativo para AutoGluon são 0,2985 e 1,01% para a soma relativa, e 0,9813 e 1,01% para a fluência dos 30 grupos. R²=0,4406 refere-se ao índice ponderado, não ao espectro nem a esse buildup. O índice ponderado foi retirado do texto principal para manter o escopo do artigo.

## Scripts históricos de figuras

A pasta `Recuperados/02_Python_no_SSD` contém `Fase 3 - Análise Estatística (PSSD).py`, que gera gráficos SHAP, permutação, dependência parcial, resíduos e erros por características; `Fase 3 - Análise Estatística da fluência (PSSD).py`, que gera diagnóstico de fluência; `Fatores de buildup (PSSD).py`, que gera gráfico de buildup; e `Figuras da Análise Estatística (PSSD).py`, que gera gráficos de erros. Essas rotinas são compatíveis com tipos de figuras do DOCX, mas não foi demonstrada identidade exata de cada imagem incorporada com um arquivo de saída ou uma versão específica do script. Os gráficos históricos de fluência e buildup empregam a fórmula histórica cuja inconsistência é descrita acima.
