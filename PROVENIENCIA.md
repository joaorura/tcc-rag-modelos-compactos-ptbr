# Proveniência

De onde veio cada arquivo. Este repositório tem histórico novo; os arquivos foram exportados, por script (`git show <commit>:<caminho>`), de dois repositórios:

- **repositório do experimento** (`github.com/joaorura/rag_eval`, que depois passou a abrigar outros estudos), congelado no commit `4b6ebf4f2d32852b506533d9e677434454135506` (2026-12-05); os arquivos de `proveniencia/` vêm de commits mais antigos, indicados um a um abaixo;
- **repositório de escrita do TCC** (privado), commit `89d15f272188bc9f9aaf131b151694e661b862ed` (2026-12-08): scripts de análise, testes e figuras.

Os hashes de commit são informação, não endereço: o histórico do `rag_eval` já foi reescrito uma vez e pode ser de novo. O que identifica cada arquivo é o SHA-256, registrado em `proveniencia/manifesto.json` (origem e destino de cada arquivo copiado) e em `SHA256SUMS`.

## Dados do experimento

Copiados sem alteração (SHA-256 de origem = destino), do commit de congelamento do `rag_eval`. Conferido: o conteúdo de `git show` é igual ao da árvore de trabalho. Os caminhos `c:\Users\...` (com o nome de usuário do sistema Windows) dentro de `dados/persist/` e dos notebooks foram mantidos por fidelidade à origem. O mesmo vale para os caminhos `d:\GitHub\rag_eval\data\...` (16 ocorrências em 16 linhas), que aparecem em 8 linhas de `dados/result_gpt4omini_deepseek-r1-1.5b.csv` (7) e `dados/result_gpt4omini_deepseek-r1-8b.csv` (1) e em 8 linhas de 5 CSVs parciais de `proveniencia/` (`07-deepseek-r1-1.5b_2025-02-02/parciais/` lotes 1, 2, 4 e 5; `06-deepseek-r1-8b_2025-01-28_a_2025-02-02/parciais/` lote 3); os CSVs não foram alterados (SHA-256 de origem = destino).

| arquivo no repositório | caminho de origem | SHA-256 |
|---|---|---|
| `dados/testset_openai_4omini.jsonl` | `testset_openai_4omini.jsonl` | `05543aadbca21184b6da18ae3339dedee48d88d0bbbad001c884b76e13858946` |
| `dados/result_gpt4omini_gpt4omini.csv` | `result_gpt4omini_gpt4omini.csv` | `f04e817f96afd09a5e3db7ff2b20af8a2fca3265ce277372a149959cb9b39ac5` |
| `dados/result_gpt4omini_llama3.2_3b.csv` | `result_gpt4omini_llama3.2_3b.csv` | `e806decbd806d2fa9ffd084dd0847eeb98a444637689da3e2b1b7bb8a049cb6a` |
| `dados/result_gpt4omini_mixtral-8x7b-instruct.csv` | `result_gpt4omini_mixtral-8x7b-instruct.csv` | `569842add11d1a0edfc30b7430a5de6af628f1604bf279206ddc1b0869960f9c` |
| `dados/result_gpt4omini_deepseek-r1-8b.csv` | `result_gpt4omini_deepseek-r1-8b.csv` | `8456bbdee1b0f102c76992ee36291f7c43f1049961f1dc14176a899dc76d6b22` |
| `dados/result_gpt4omini_llama3.2_1b.csv` | `result_gpt4omini_llama3.2_1b.csv` | `66faefde178a3339fa11e08bc73398bb4cb4d87cddbebd9a1e102e7195719a38` |
| `dados/result_gpt4omini_deepseek-r1-1.5b.csv` | `result_gpt4omini_deepseek-r1-1.5b.csv` | `5fd94c7dc37c09e90a80d8394ec428979973dc33f9a84522e129933da5326c51` |
| `dados/persist/default__vector_store.json` | `persist/default__vector_store.json` | `a45215a3213041dbda76f8b5688eec39c94766b528f315612b976f2e29c6e650` |
| `dados/persist/docstore.json` | `persist/docstore.json` | `20cc8cc33a5f2dac27ef32add5da8b68b4d2a642314f07f76a331a8d4920c1ca` |
| `dados/persist/graph_store.json` | `persist/graph_store.json` | `8e0a77744010862225c69da83c585f4f8a42fd551b044ce530dbb1eb6e16742c` |
| `dados/persist/image__vector_store.json` | `persist/image__vector_store.json` | `d17ed74c1649a438e518a8dc56a7772913dfe1ea7a7605bce069c63872431455` |
| `dados/persist/index_store.json` | `persist/index_store.json` | `c235ab3e66c4069f2ba83094de46daab4ae26f0df9262a5e260490f8ae3acb85` |

O arquivo `dados/classificacao_testset.csv` e os de `dados/anotacoes/` são novos: vêm da classificação linha a linha do conjunto de testes feita em 08/12/2026 (Seção 3.5 do TCC), em parte por regra reproduzível e em parte por anotação manual. Ver `scripts/contar_classificacao_testset.py`.

## Pipeline do experimento

Estado final do código no commit de congelamento (`util.py`, `combine.py`, `ragas_custom_2/`, as duas reescritas anteriores em `historico/`) e os quatro `requirements.txt` distintos do histórico:

| arquivo | commit de origem | usado em |
|---|---|---|
| `pipeline/requirements/geracao-testset.txt` | `5cc9c97` | geração do conjunto de testes (RAGAS 0.2.2, LlamaIndex 0.11.19) |
| `pipeline/requirements/rodada-gpt4omini.txt` | `901b490` | rodada do GPT-4o-mini (RAGAS 0.2.3, LlamaIndex 0.11.20) |
| `pipeline/requirements/rodadas-llama-api-2025.txt` | `4253687` | rodadas via LlamaAPI de 2025: Llama 3.2 3B e 1B, Mixtral 8x7B (LlamaIndex 0.12.10) |
| `pipeline/requirements/rodadas-ollama-2025.txt` | `021ff39` | rodadas via Ollama de 2025: DeepSeek-R1 8B e 1.5B (LlamaIndex 0.12.10, llms-ollama 0.5.0) |

## Instantâneos por rodada

Cada pasta de `proveniencia/<rodada>/<data>_<hash>/` guarda o estado dos arquivos do experimento em um commit que o Apêndice B cita para a rodada (`evaluate.ipynb`, `requirements.txt`, `util.py`, `combine.py` ou `testa.py`, `ragas_custom_2/` e, na rodada 01, `dataset.ipynb`). `parciais/` tem os CSVs de lote na última versão gravada.

| rodada | commit | data (fuso -0300) | assunto do commit |
|---|---|---|---|
| 01-geracao-testset_2024-10-29 | `5cc9c97` | 2024-10-29 18:38:41 -0300 | up |
| 02-gpt4omini_2024-10-31_a_2024-11-03 | `20dc40b` | 2024-10-31 15:26:43 -0300 | up |
| 02-gpt4omini_2024-10-31_a_2024-11-03 | `0015237` | 2024-11-01 11:53:13 -0300 | up |
| 02-gpt4omini_2024-10-31_a_2024-11-03 | `a91ed19` | 2024-11-03 15:50:12 -0300 | up |
| 02-gpt4omini_2024-10-31_a_2024-11-03 | `901b490` | 2024-11-03 16:17:42 -0300 | up |
| 03-llama3.2-3b_2025-01-17 | `4253687` | 2025-01-17 11:35:42 -0300 | up |
| 04-llama3.2-1b_2025-01-23 | `609fa1e` | 2025-01-23 13:36:32 -0300 | up |
| 04-llama3.2-1b_2025-01-23 | `7c1b265` | 2025-01-23 13:53:10 -0300 | Up |
| 05-mixtral-8x7b_2025-01-23 | `f52bf7f` | 2025-01-23 17:21:08 -0300 | up |
| 05-mixtral-8x7b_2025-01-23 | `90aa55b` | 2025-01-23 22:56:48 -0300 | up |
| 05-mixtral-8x7b_2025-01-23 | `437046d` | 2025-01-23 22:57:36 -0300 | UP |
| 06-deepseek-r1-8b_2025-01-28_a_2025-02-02 | `021ff39` | 2025-01-28 11:24:03 -0300 | up |
| 06-deepseek-r1-8b_2025-01-28_a_2025-02-02 | `5ead925` | 2025-02-02 16:57:05 -0300 | up |
| 06-deepseek-r1-8b_2025-01-28_a_2025-02-02 | `dff3232` | 2025-02-02 16:58:18 -0300 | up |
| 07-deepseek-r1-1.5b_2025-02-02 | `0d47045` | 2025-02-02 22:45:16 -0300 | up |
| 07-deepseek-r1-1.5b_2025-02-02 | `7f22ef7` | 2025-02-02 22:46:11 -0300 | up |

`proveniencia/evaluate_todas_as_versoes/` guarda as 22 versões de `evaluate.ipynb` do histórico (`git log --all`), que `scripts/recontar_amostras.py` varre à procura de registros de tempo e VRAM (não há). O mapa `evaluate_por_commit` do manifesto diz qual versão vale em cada commit citado.

**Workers do lote 3 do DeepSeek-R1 8B (Tabela B.2, nota (a)).** `scripts/recontar_amostras.py` associa cada CSV parcial ao caderno do *commit em que o arquivo foi adicionado*; o `result_gpt4omini_deepseek-r1-8b_3.csv` entrou no histórico em `5ead925` (`index_csv` 5, `max_workers` 2), de modo que a linha `4. lotes deepseek-r1-8b` imprime `3:27 (5ead925 t=600 w=2)`. O caderno que de fato gerou o lote 3 é o de `021ff39` (`index_csv` 3, `max_workers` 1; `proveniencia/evaluate_todas_as_versoes/2025-01-28_1124_021ff39.ipynb`), que é o que a nota (a) do TCC (1 *worker* no lote 3, 2 nos lotes 4 e 5) registra; o mesmo script do repositório do TCC (`scripts/recontar_amostras.py`, `89d15f2`) tem essa mesma lógica e saída. A saída foi mantida sem alteração (o rótulo é uma heurística de exibição; um ajuste mudaria o JSON de `resultados/recontagem.json` e o teste diferencial acima), e as linhas `4. notebook 021ff39` e `4. notebook 5ead925` da mesma saída trazem os valores que sustentam o TCC.

### Arquivos parciais (lotes)

| arquivo | adicionado em | última versão gravada em |
|---|---|---|
| `proveniencia/07-deepseek-r1-1.5b_2025-02-02/parciais/result_gpt4omini_deepseek-r1-1.5b_1.csv` | `0d47045` | `0d47045` |
| `proveniencia/07-deepseek-r1-1.5b_2025-02-02/parciais/result_gpt4omini_deepseek-r1-1.5b_2.csv` | `0d47045` | `0d47045` |
| `proveniencia/07-deepseek-r1-1.5b_2025-02-02/parciais/result_gpt4omini_deepseek-r1-1.5b_3.csv` | `0d47045` | `0d47045` |
| `proveniencia/07-deepseek-r1-1.5b_2025-02-02/parciais/result_gpt4omini_deepseek-r1-1.5b_4.csv` | `0d47045` | `0d47045` |
| `proveniencia/07-deepseek-r1-1.5b_2025-02-02/parciais/result_gpt4omini_deepseek-r1-1.5b_5.csv` | `0d47045` | `0d47045` |
| `proveniencia/06-deepseek-r1-8b_2025-01-28_a_2025-02-02/parciais/result_gpt4omini_deepseek-r1-8b_1.csv` | `021ff39` | `021ff39` |
| `proveniencia/06-deepseek-r1-8b_2025-01-28_a_2025-02-02/parciais/result_gpt4omini_deepseek-r1-8b_2.csv` | `021ff39` | `021ff39` |
| `proveniencia/06-deepseek-r1-8b_2025-01-28_a_2025-02-02/parciais/result_gpt4omini_deepseek-r1-8b_3.csv` | `5ead925` | `5ead925` |
| `proveniencia/06-deepseek-r1-8b_2025-01-28_a_2025-02-02/parciais/result_gpt4omini_deepseek-r1-8b_4.csv` | `5ead925` | `5ead925` |
| `proveniencia/06-deepseek-r1-8b_2025-01-28_a_2025-02-02/parciais/result_gpt4omini_deepseek-r1-8b_5.csv` | `5ead925` | `5ead925` |
| `proveniencia/02-gpt4omini_2024-10-31_a_2024-11-03/parciais/result_gpt4omini_gpt4omini_1.csv` | `20dc40b` | `20dc40b` |
| `proveniencia/02-gpt4omini_2024-10-31_a_2024-11-03/parciais/result_gpt4omini_gpt4omini_2.csv` | `0015237` | `0015237` |
| `proveniencia/02-gpt4omini_2024-10-31_a_2024-11-03/parciais/result_gpt4omini_gpt4omini_3.csv` | `a91ed19` | `a91ed19` |
| `proveniencia/04-llama3.2-1b_2025-01-23/parciais/result_gpt4omini_llama3.2_1b_1.csv` | `609fa1e` | `609fa1e` |
| `proveniencia/04-llama3.2-1b_2025-01-23/parciais/result_gpt4omini_llama3.2_1b_2.csv` | `609fa1e` | `609fa1e` |
| `proveniencia/04-llama3.2-1b_2025-01-23/parciais/result_gpt4omini_llama3.2_1b_3.csv` | `609fa1e` | `609fa1e` |
| `proveniencia/04-llama3.2-1b_2025-01-23/parciais/result_gpt4omini_llama3.2_1b_4.csv` | `609fa1e` | `609fa1e` |
| `proveniencia/04-llama3.2-1b_2025-01-23/parciais/result_gpt4omini_llama3.2_1b_5.csv` | `609fa1e` | `609fa1e` |
| `proveniencia/04-llama3.2-1b_2025-01-23/parciais/result_gpt4omini_llama3.2_1b_6.csv` | `609fa1e` | `609fa1e` |
| `proveniencia/05-mixtral-8x7b_2025-01-23/parciais/result_gpt4omini_mixtral-8x7b-instruct_1.csv` | `f52bf7f` | `f52bf7f` |
| `proveniencia/05-mixtral-8x7b_2025-01-23/parciais/result_gpt4omini_mixtral-8x7b-instruct_2.csv` | `90aa55b` | `90aa55b` |
| `proveniencia/05-mixtral-8x7b_2025-01-23/parciais/result_gpt4omini_mixtral-8x7b-instruct_3.csv` | `90aa55b` | `90aa55b` |
| `proveniencia/05-mixtral-8x7b_2025-01-23/parciais/result_gpt4omini_mixtral-8x7b-instruct_4.csv` | `90aa55b` | `90aa55b` |
| `proveniencia/05-mixtral-8x7b_2025-01-23/parciais/result_gpt4omini_mixtral-8x7b-instruct_5.csv` | `90aa55b` | `90aa55b` |

O Llama 3.2 3B não tem arquivos parciais, o que concorda com o Apêndice B ("Não registrado").

## Scripts e testes (cópias com ajuste mínimo)

Copiados do repositório do TCC e ajustados só nos caminhos de dados, na saída das figuras, no uso dos instantâneos no lugar do histórico git e na variável `TCC_DIR`. A lógica de cálculo não mudou (a única exceção é a semente de `relevancia_sem_zeros.py`, P6); cada diferença está em `proveniencia/patches/*.diff`.

| arquivo | ajustes | SHA-256 de origem | SHA-256 do arquivo aqui |
|---|---|---|---|
| `scripts/calcular_numeros_tcc.py` | P1, P5 (`proveniencia/patches/calcular_numeros_tcc.diff`) | `c52a1aef3ea0e8c39dc0d5910f2576a12c57795fb002547d7b0f73decbab0e30` | `acb92bfc2e2e4d94bc1af10e55f86a39fc7a0f32fea8958218fb7682803ef7f8` |
| `scripts/relevancia_sem_zeros.py` | P1, P5, P6 (`proveniencia/patches/relevancia_sem_zeros.diff`) | `acea0401d9465032fc5512727c67952adac5394bd95e9d0502affd861e99fe65` | `7254f94cc0da814238463a15ac07ffbefcbec548c06ad30e1f70d878afdf8c15` |
| `scripts/gerar_figuras_rag.py` | P1, P2 (`proveniencia/patches/gerar_figuras_rag.diff`) | `6d1c6db119f9cae0237533855970416ed280c3bb57bf8fcd1d26f919f5709271` | `0e0b3048da3e5d87cac7ed620dd66d43bac5e2adb78fda4a126ff2d32251fcfa` |
| `scripts/recontar_amostras.py` | P1, P3 (`proveniencia/patches/recontar_amostras.diff`) | `cb0af80271fe11798ae1c8f4d49ac991a185ed4e539f71ff2ac1584f921e11e5` | `14bca03a2a731c750293b2c00fa9b65a2c7dd2e14ff4560e6eb56f4f28e78189` |
| `scripts/gerar_tabelas.py` | P4 (`proveniencia/patches/gerar_tabelas.diff`) | `88f9c492539b919cae74a649f8c0bca13054d1ed25e1dac06ce1c2be67da6b9d` | `5e8e4ba21b006b1b44e37aec7380793b71b33361ea719824eb447b3d6a190f94` |
| `tests/test_numeros_tcc.py` | P1, P4 (`proveniencia/patches/test_numeros_tcc.diff`) | `31de59fd6e12ab8f7f37146a9c4e5c6cf2d6715a3a770a91882e0505d42bf527` | `18417a52d8f67da552ea704dc637c0b81b43bd4a04ecf19515e15b427b10a401` |
| `tests/test_recontar_amostras.py` | P3, P4 (`proveniencia/patches/test_recontar_amostras.diff`) | `f8a99aa1d8a6b1bd9552d5d03c1bad3c4b15e99c975b84d99d937de54027b22f` | `ea69a17b1af0f351d0f6e4bf4e77d422f361c2c20fc298de5eb04735824a03ae` |
| `tests/test_gerar_tabelas.py` | P4 (`proveniencia/patches/test_gerar_tabelas.diff`) | `a8628ea453a546a328058717a6a89a4039711d0770559cc3ff027e547c86ecd1` | `b4fd21dc4249222af757c461db3c5a2143fe020a2d67be00c7f23e8d00ccc2b0` |

Ajustes: **P1** caminho padrão dos dados vira `<raiz>/dados` (a variável `RAG_EVAL_DIR` continua valendo); **P2** saída padrão das figuras vira `resultados/figuras`; **P3** `recontar_amostras.py` lê os instantâneos de `proveniencia/` no lugar de `git show` no `rag_eval` (com `RECONTAR_HISTORICO=git` volta ao histórico); **P4** `TCC_DIR` nos testes e em `gerar_tabelas.py --comparar`, com a pasta `tcc/` como padrão (ausente: os testes ancorados no texto são pulados); **P5** `meta.dados` (JSON) grava o caminho de dados relativo à raiz do repositório (`dados`), ou só o nome da pasta quando ela está fora, em vez do caminho absoluto, e o teste confere isso; **P6** `relevancia_sem_zeros.py` usa a semente do *bootstrap* do Capítulo 4 (20261022, que antes era 1) e imprime o caminho dos dados no mesmo formato relativo; a mesma troca de semente foi commitada no repositório do TCC em `7aec61d` (origem de `scripts/relevancia_sem_zeros.py`; o SHA-256 de origem confere com esse commit). Nos `.diff`, o caminho local do autor (`/home/.../rag_eval`) aparece mascarado como `<caminho-local>/rag_eval`; fora isso o diff é exatamente o ajuste.

Figuras de `resultados/figuras/` (3 PNGs usados no texto): bytes idênticos aos de `TCC/Cap04/` no commit de congelamento do TCC.

## Arquivos novos

Escritos para este repositório (não existem nas origens):

| arquivo | descrição |
|---|---|
| `dados/classificacao_testset.csv` | classificação linha a linha do conjunto de testes (Seção 3.5); origem: levantamento de 08/12/2026 |
| `dados/anotacoes/grafia_ids.txt` | lista dos 30 ids com erro de grafia |
| `dados/anotacoes/fora_do_tema_ids.txt` | lista dos 10 ids fora do domínio ou de rodapé |
| `corpus/MANIFESTO.csv` | 16 PDFs: nome, páginas, bytes, SHA-256 dos arquivos usados, URL de origem e conferência remota |
| `corpus/baixar_corpus.py` | baixa e confere o SHA-256 |
| `README.md` |  |
| `LICENSE-DADOS.md` |  |
| `NOTICE` |  |
| `CITATION.cff` |  |
| `.gitattributes` |  |
| `.gitignore` |  |
| `requirements-analise.txt` |  |
| `pytest.ini` |  |
| `LICENSE` | texto da Apache-2.0 |
| `licencas/CC-BY-4.0.txt` | texto legal da CC BY 4.0 |
| `scripts/contar_classificacao_testset.py` |  |
| `scripts/imprimir_tabelas.py` |  |
| `scripts/trechos_vs_indice.py` |  |
| `scripts/ordem_sem_degeneradas.py` | ordem do ranking (média das 14 métricas) sem as 27 e sem as 56 amostras degeneradas (Seção 4.1.1) |
| `scripts/concordancia_entre_rodadas.py` | coincidência por amostra entre rodadas de 2025 e variação da precisão do contexto (Seção 3.7.4) |
| `scripts/contar_paginas_indice.py` | 57 das 58 páginas com texto no índice de referência (Seção 3.5.1) |
| `tests/test_classificacao_testset.py` |  |
| `tests/test_corpus.py` |  |
| `tests/test_proveniencia.py` |  |
| `tests/test_reproducao.py` |  |
| `tests/test_ordem_e_concordancia.py` | testes da ordem sem as degeneradas e da coincidência entre rodadas |
| `tests/test_paginas_indice.py` | teste das páginas com texto do índice |
| `resultados/numeros_tcc.json` | recálculo congelado de todos os números do Capítulo 4, da Conclusão e do Resumo |
| `resultados/relevancia_sem_zeros.txt` | zeros da relevância e IC sem as amostras zeradas |
| `resultados/recontagem.json` | saída de recontar_amostras.py --json (instantâneos) |
| `resultados/tabelas/tabela_4_1_ranking.md` | tabela do Capítulo 4 em Markdown |
| `resultados/tabelas/tabela_4_2_medias.md` | tabela do Capítulo 4 em Markdown |
| `resultados/tabelas/tabela_4_3_idioma.md` | tabela do Capítulo 4 em Markdown |
| `resultados/contagem_classificacao_testset.txt` | recontagem da Seção 3.5 |
| `resultados/trechos_vs_indice.txt` | trechos recuperados x índice de referência |
| `resultados/ordem_sem_degeneradas.txt` | saída congelada de ordem_sem_degeneradas.py |
| `resultados/concordancia_entre_rodadas.txt` | saída congelada de concordancia_entre_rodadas.py |
| `resultados/paginas_indice.txt` | saída congelada de contar_paginas_indice.py |

## Evidência de equivalência (teste diferencial)

Na montagem, cada recálculo foi feito duas vezes e comparado:

- `calcular_numeros_tcc.py`: script original do TCC contra o `rag_eval` x script deste repositório contra `dados/`: JSON idêntico (exceto `meta.dados`): **True**; idêntico ao recálculo-base do plano: **True**.
- `relevancia_sem_zeros.py`: na montagem, saída idêntica à do original (exceto a linha do caminho); depois da troca de semente (P6), refeita nos dois lados (a deste repositório sobre `dados/`, a do repositório do TCC sobre o `rag_eval`): idêntica, exceto a linha do caminho. As conclusões (3 dos 4 compactos sem se distinguir do GPT-4o-mini, o DeepSeek-R1 8B acima) não mudam com a semente.
- `recontar_amostras.py --json`: original lendo o git do `rag_eval` x esta versão lendo o git x esta versão lendo os instantâneos, idênticos: **True** (SHA-256 da saída: `929d1af605ebe5b8b43159a298f4cc12b635e3634508bc60fb3d926b3ffbf391`); saída em texto idêntica: **True**.

