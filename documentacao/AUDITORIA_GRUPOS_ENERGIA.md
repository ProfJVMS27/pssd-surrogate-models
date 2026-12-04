# Relação entre grupos e energias

O `utilities.py` distribuído com o PSSD lista os primeiros 30 limites superiores de energia: 0,01; 0,015; 0,02; 0,03; ...; 0,5; 0,6; 0,8; ...; 10 MeV. `2. data_extraction.py` usa essa lista, na mesma ordem, para nomear as colunas `Flux_<energia>MeV`. O script `10. EBFs_generation.py` fornece os limites dos intervalos, iniciando em zero. Portanto, com contagem iniciada em 1, o bin 15 é o grupo de 0,5 a 0,6 MeV, rotulado pelo limite superior `Flux_0.6MeV`; não significa que todos os fótons nesse grupo tenham exatamente 0,6 MeV.

Foi conferida a correspondência de todas as 30 colunas entre `Usable_Data.csv` e `relative_factors_data.csv`: para os valores positivos, o maior erro absoluto entre o valor armazenado e `log10` do fator correspondente foi 1,78e-15; todos os zeros correspondem ao marcador -5. Logo, a conversão para `bin_1` ... `bin_30` preservou a ordem dessa lista.

O DOCX usa explicitamente a fórmula linear `E = 0.01 + (i - 1) * 9.99 / 29`. Ela fornece 4,8327586 MeV para i=15, explicando o número 4,83 no DOCX. A fórmula descreve uma grade uniforme, diferente da grade efetivamente usada na base PSSD; aplicar essa fórmula como rótulo dos dados existentes não altera os valores, mas identifica incorretamente os intervalos.

Também foi consultada a Tabela 2 do PDF histórico de Tang recuperado. Ela usa índices de 0 a 29 e associa o índice 14 a 0,6 MeV e o índice 15 a 0,8 MeV, coerente com a lista da base. O artigo está retratado e foi consultado aqui exclusivamente para esclarecer seu sistema de numeração, não para sustentar suas conclusões científicas.

O logaritmo citado nos artigos e no processamento é aplicado aos fatores relativos de fluência, não é uma indicação de que os 30 limites de energia formem uma grade uniformemente logarítmica. As energias fornecidas são não uniformes; não se deve supor uma fórmula logarítmica regular para reconstruí-las.
