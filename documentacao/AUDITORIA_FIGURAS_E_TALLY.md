# Rastreabilidade das figuras e do tally

## Figuras

O DOCX contém nove figuras numeradas, compostas por 11 imagens PNG incorporadas. Foram examinados os hashes SHA-256 de 984 imagens na árvore `Recuperados`. Os únicos hashes idênticos são cópias extraídas do próprio DOCX durante trabalhos anteriores. Não se localizou uma saída independente, idêntica por bytes, que comprove a execução e a versão do script de origem. A imagem pode ter sido recortada, recomprimida ou montada antes da inserção; a simples semelhança do nome não é prova. Assim, não é possível determinar o número exato de scripts empregados no DOCX a partir dessas evidências.

As legendas e a inspeção do código permitem identificar candidatos, não comprovar autoria ou execução exata:

| Figura do DOCX | Conteúdo | Candidatos recuperados ou situação |
|---|---|---|
| 1 | Diagrama do fluxo metodológico | Origem não identificada; não necessariamente produzido por Python. |
| 2 | Diagrama da cadeia AutoGluon | Origem não identificada; configuração histórica não corresponde ao experimento atual. |
| 3 | Distribuição do erro de fluência | `Fase 3 - Análise Estatística da fluência (PSSD).py`, entre os candidatos. |
| 4 | Dispersão espectral | `PSSD - Fase 3.py` e `Figuras da Análise Estatística (PSSD).py`, entre os candidatos. |
| 5 | Erros por variáveis | `Fase 3 - Análise Estatística (PSSD).py`, entre os candidatos. |
| 6 | Dispersão de fluência e buildup | Scripts históricos de fluência e `Fatores de buildup (PSSD).py`, entre os candidatos. |
| 7 | SHAP | `Fase 3 - Análise Estatística (PSSD).py`, entre os candidatos. |
| 8 | Importância por permutação | Mesmo script de análise estatística, entre os candidatos. |
| 9 | Dependência parcial | Mesmo script de análise estatística, entre os candidatos. |

As versões em `scripts_figuras_adaptados` reproduzem tipos de gráfico dos fluxos históricos de fluência e buildup usando os resultados atuais. Elas são adaptações novas; não demonstram que os arquivos originais recuperados geraram exatamente as imagens incorporadas. Os scripts originais não foram alterados. Os gráficos antigos de fluência e buildup não devem ser reutilizados para os resultados novos, pois usavam transformação e normalização diferentes das corrigidas.

## Tally e grandezas

Os arquivos `Output_Data_Raw/*/*_Output.out` recuperados iniciam com tabelas `surface` e `energy`; não são a saída integral de execução com o cartão de entrada que configurou o tally. A própria publicação do PSSD informa que os resultados foram pré-processados para um formato compacto. A Figura 6 dessa publicação apresenta o bloco de tally como reticências. O script `1. extraction_from_raw.py` localiza o tally 2 para a fluência e inclui rotinas comentadas para tally 12 identificado como não colisão; o script de extração não demonstra, por si, todos os filtros aplicados originalmente no RMC.

O índice central do ZIP oficial do Figshare (arquivo 54194171, 9.766 entradas) foi consultado por requisições HTTP parciais em 4 de dezembro de 2026. Não foram encontrados arquivos com extensão `.inp`, `.in` ou `.input`, nem nomes contendo `input`. Isso não prova que toda a informação esteja ausente de outros formatos, mas não fornece o cartão de entrada RMC necessário para verificação direta.

O artigo PSSD descreve resposta total com componentes direta e espalhada e informa que existem diferentes produtos processados, inclusive dados sem a contribuição não colidida. O fato de ambos os tipos existirem impede inferir a configuração específica apenas pelo nome do arquivo. Os fatores normalizados conferem com a fluência de grupo dividida pela não colidida, e o grupo da energia da fonte excede essa última em todos os registros. Isso dá apoio forte, porém indireto, à interpretação da soma como buildup de fluência restrito aos 30 grupos. A confirmação direta exige o input RMC com a definição e filtros do tally usado na produção, ou esclarecimento documentado dos autores do PSSD.

Fontes: https://pmc.ncbi.nlm.nih.gov/articles/PMC12391441/ e https://rmc-doc.reallab.org.cn/en/usersguide/Tally.html.

Em 4 de dezembro de 2026, o autor esclareceu que somente os autores do PSSD operaram o código RMC e que não dispõe dos arquivos de entrada. A análise prossegue utilizando a descrição e os dados publicados do PSSD como referência; a interpretação da soma dos 30 grupos como buildup permanece baseada nessa descrição e nas evidências do processamento, e não em uma inspeção direta do cartão de tally. As correções do tratamento de logaritmo e normalização descritas em `RECONCILIACAO_FLUENCIA_BUILDUP.md` continuam necessárias.
