# tcc-rag-modelos-compactos-ptbr

Dados, código e análises do TCC **"Avaliação de LLMs Compactos em RAG Técnico em Português"** (João Messias Lima Pereira, IC/UFAL, 2026).

## 1. O que é

O estudo verifica se é viável usar modelos de linguagem compactos (1 a 8 bilhões de parâmetros) como geradores de respostas técnicas em português em um sistema RAG (*Retrieval-Augmented Generation*). Examina três dimensões: o desempenho nas métricas em relação a modelos de referência, o idioma das respostas e a execução local em unidade de processamento gráfico (GPU) de consumo de 6 GB. Seis modelos geradores rodam no mesmo *pipeline*. Quatro são compactos: o Llama 3.2 1B e o Llama 3.2 3B, executados via API em nuvem (para que as rodadas terminassem mais rápido que na execução local), e as versões destiladas do DeepSeek-R1 de 1,5 e de 8 bilhões de parâmetros, executadas localmente no Ollama com quantização Q4_K_M; a execução local é a dos dois DeepSeek-R1, em condições apenas observadas (cerca de 5 GB de memória de vídeo e de 30 a 60 s por resposta no DeepSeek-R1 8B), sem registro em *log*. Os de referência são o GPT-4o-mini e o Mixtral 8x7B. A avaliação usa 132 amostras (128 perguntas distintas) geradas automaticamente a partir de 16 PDFs e 17 métricas do RAGAS 0.2.3, com o GPT-4o-mini como juiz.

**O que este repositório permite:** recalcular, sem chamar nenhuma API, todos os números, tabelas e figuras do Capítulo 4 (e os da Conclusão, do Resumo e do Apêndice B) a partir dos resultados brutos dos seis modelos, e conferir de onde veio cada arquivo.

**O que não permite:** reexecutar as rodadas do experimento. Isso exige APIs pagas (OpenAI e LlamaAPI), o Ollama e versões de bibliotecas que podem não estar mais disponíveis; o código e os cadernos de `pipeline/` e `proveniencia/` são registro do que foi feito, não um roteiro de reexecução.

## 2. Mapa do repositório

```
README.md  LICENSE  LICENSE-DADOS.md  NOTICE  CITATION.cff  PROVENIENCIA.md  SHA256SUMS
requirements-analise.txt   pytest.ini   .gitattributes   .gitignore
corpus/        manifesto dos 16 PDFs (nome, páginas, tamanho, SHA-256, URL de origem) e script de download e conferência
dados/         conjunto de testes, resultados dos seis modelos, classificação do conjunto, índice de referência (persist/)
pipeline/      código do experimento no estado final: util.py, combine.py, ragas_custom_2/ (RAGAS adaptado) e requirements
proveniencia/  instantâneos do repositório de desenvolvimento por rodada, as 22 versões de evaluate.ipynb, manifesto.json e patches
scripts/       recálculo dos números, tabelas, figuras e recontagens (ordem sem as amostras degeneradas, coincidência entre rodadas, páginas do índice)
tests/         testes que ligam o recálculo aos resultados congelados (e, com os fontes do TCC, ao texto)
resultados/    saídas congeladas: números (JSON), tabelas em Markdown, figuras e recontagens
```

## 3. Mapa TCC → arquivo → comando

| No TCC | Arquivo | Comando |
|---|---|---|
| Seção 3.3 (corpus, 16 PDFs, 58 páginas) | `corpus/MANIFESTO.csv` | `python corpus/baixar_corpus.py --so-conferir` |
| Seção 3.5 (conjunto de testes) | `dados/testset_openai_4omini.jsonl`, `dados/classificacao_testset.csv`, `dados/anotacoes/` | `python scripts/contar_classificacao_testset.py` |
| Tabela 3.1 (modelos, provedores, quantização) | nomes e provedores nas chamadas `LlamaAPI(model=...)` e `Ollama(model=...)` dos notebooks de `proveniencia/`; a quantização (Q4_K_M), o número de parâmetros e o tamanho de cada modelo são informação do TCC, sem registro nos dados (ver o item 6 do mapa da seção 7) | `grep -rhoE "(LlamaAPI\|Ollama)\(model=[^,)]*" proveniencia/*/*/evaluate.ipynb \| sort -u` (a saída inclui também modelos de versões exploratórias dos cadernos) |
| Seção 3.6 e Apêndice A (RAGAS em português) | `pipeline/ragas_custom_2/`, `pipeline/util.py` (função `import_ragas_custom()`) | |
| Tabela A.1 (os nove arquivos do RAGAS sobrescritos) | os nove arquivos de `pipeline/ragas_custom_2/` (a coluna "efeito nos resultados" é análise do TCC); as duas reescritas anteriores estão em `pipeline/historico/` | `find pipeline/ragas_custom_2 -name '*.py' \| sort` |
| Seção 3.7 (protocolo, *bootstrap*) | `scripts/calcular_numeros_tcc.py` | `python scripts/calcular_numeros_tcc.py --saida saida/numeros.json` |
| Tabelas 4.1, 4.2 e 4.3 | `resultados/tabelas/` | `python scripts/imprimir_tabelas.py --json saida/numeros.json` |
| Figuras 4.1, 4.2 e 4.3 | `resultados/figuras/` | `python scripts/gerar_figuras_rag.py --dados dados --saida saida/figuras` |
| Figura 2.2 (memória de vídeo, FP16 e Q4_K_M, frente ao limite de 6 GB) | AUSENTE-DECLARADO: os valores são aproximados, "sem registro em *log*"; o de 16 GB do modelo de 8B em FP16 é a conta 8 bilhões x 2 bytes. TCC, p. 16 e p. 29 | |
| Figura 2.4 (exemplo de fidelidade) | linha 76 (base 0) de `dados/testset_openai_4omini.jsonl` e a resposta do GPT-4o-mini em `dados/result_gpt4omini_gpt4omini.csv` | |
| Ordem do *ranking* sem as 27 e sem as 56 amostras degeneradas (Seção 4.1.1) | `resultados/ordem_sem_degeneradas.txt` | `python scripts/ordem_sem_degeneradas.py` |
| Coincidência por amostra de 90% a 95% entre duas rodadas, e média de 0,588 a 0,618 da precisão do contexto (Seção 3.7.4) | `resultados/concordancia_entre_rodadas.txt` | `python scripts/concordancia_entre_rodadas.py` |
| Zeros da relevância da resposta (Seção 3.7) | `scripts/relevancia_sem_zeros.py` (semente 20261022, a do *bootstrap* do Capítulo 4; saída em `resultados/relevancia_sem_zeros.txt`) | `python scripts/relevancia_sem_zeros.py` |
| Seção 3.5.1 (57 das 58 páginas com texto) | `dados/persist/docstore.json`, `resultados/paginas_indice.txt` | `python scripts/contar_paginas_indice.py` |
| Referências sem resposta, contextos cortados, idioma, lotes (3.5, 4.1, Apêndice B) | `scripts/recontar_amostras.py` | `python scripts/recontar_amostras.py` |
| Tabela B.1 (versões de *software*) | `pipeline/requirements/` | |
| Tabela B.2 (*timeout*, *workers*, lotes) | `proveniencia/` (notebooks e CSVs parciais por rodada); leia a nota sobre os *workers* do DeepSeek-R1 8B logo abaixo da tabela | `python scripts/recontar_amostras.py` |
| Apêndice B, último item (índice de referência) | `dados/persist/` | `python scripts/trechos_vs_indice.py` |

**Nota sobre a Tabela B.2 (*workers* do DeepSeek-R1 8B).** A linha `4. lotes deepseek-r1-8b` da saída de `scripts/recontar_amostras.py` mostra, por lote, o estado do caderno no *commit* em que o CSV parcial foi adicionado ao histórico; para o lote 3 isso dá `3:27 (5ead925 t=600 w=2)`. Esse rótulo é a data de entrada do arquivo, não o caderno que gerou o lote. A nota (a) da Tabela B.2 (1 *worker* no lote 3 e 2 nos lotes 4 e 5) corresponde às linhas `4. notebook 021ff39` (`index_csv` 3, `max_workers` 1) e `4. notebook 5ead925` (`index_csv` 5, `max_workers` 2) da mesma saída, e os cadernos estão em `proveniencia/06-deepseek-r1-8b_2025-01-28_a_2025-02-02/` (`2025-01-28_021ff39/` e `2025-02-02_5ead925/`, e `proveniencia/evaluate_todas_as_versoes/`). O *script* foi mantido sem alteração, porque é o mesmo do repositório do TCC e porque sua saída é a que sustenta os números publicados. Ver `PROVENIENCIA.md`.

## 4. Como reproduzir os números (sem API, cerca de 1 minuto)

Python 3.12 (o do congelamento, versões em `requirements-analise.txt`). O Python 3.15.2 também foi testado, em clone limpo, e dá os mesmos números e as mesmas tabelas; outras versões não foram testadas. Se o `python` do seu sistema não for o 3.12, instale-o ao lado e crie o ambiente com ele:

```bash
uv python install 3.12 && uv venv --python 3.12 .venv     # com uv; ou: python3.12 -m venv .venv
. .venv/bin/activate
uv pip install -r requirements-analise.txt                # com pip: pip install -r requirements-analise.txt
```

Com o `python` do sistema já na versão certa, basta:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-analise.txt
mkdir -p saida
python scripts/calcular_numeros_tcc.py --saida saida/numeros.json    # cerca de 3 s; compara com resultados/numeros_tcc.json
python scripts/imprimir_tabelas.py --json saida/numeros.json         # Tabelas 4.1 a 4.3
python scripts/gerar_figuras_rag.py --dados dados --saida saida/figuras
python scripts/ordem_sem_degeneradas.py                              # Seção 4.1.1: ordem sem as 27 e sem as 56 amostras
python scripts/concordancia_entre_rodadas.py                         # Seção 3.7.4: coincidência de 90% a 95% entre rodadas
python scripts/contar_paginas_indice.py                              # Seção 3.5.1: 57 das 58 páginas com texto
pytest -q
```

Sem `TCC_DIR`, 36 testes passam (reprodução, classificação do conjunto, corpus, proveniência, ordem sem as amostras degeneradas, coincidência entre rodadas e páginas do índice) e 115 são pulados, os que ancoram cada número no texto do TCC. Com os fontes do TCC em `TCC_DIR`, passam os 151. Para rodar também esses, aponte `TCC_DIR` para a pasta com os fontes `.tex` do TCC (`TCC_DIR=/caminho/TCC pytest -q`).

Especificação estatística, em resumo: as linhas dos seis CSVs são pareadas por pergunta, referência e ordem de ocorrência; o *bootstrap* é pareado por pergunta (128 perguntas distintas), com 10.000 reamostragens e `numpy.random.default_rng(20261022)`; os intervalos de confiança são os percentis 2,5 e 97,5; a diferença entre dois modelos usa só as amostras em que ambos têm valor. Os testes comparam o recálculo com `resultados/numeros_tcc.json` (inteiros exatos, reais com tolerância de 1e-9; `meta.dados` grava o caminho relativo `dados`, nunca o absoluto); outra versão do NumPy pode mudar o sorteio, e por isso `requirements-analise.txt` fixa as versões.

`scripts/gerar_figuras_rag.py` gera também `metricas_individual_1.png` e `metricas_individual_2.png`, que não entram no texto e por isso não estão em `resultados/figuras/`. Os PNGs de `resultados/figuras/` são os do texto do TCC; figuras regeneradas podem diferir byte a byte (versão do *matplotlib*, fontes).

## 5. Versões

**Experimento** (Apêndice B do TCC, Tabela B.1): Python 3.12.7 (geração do conjunto de testes e rodada do GPT-4o-mini) e 3.12.8 (rodadas de 2025), no Windows 11; RAGAS 0.2.2 na geração e 0.2.3 na avaliação, com as modificações de `pipeline/ragas_custom_2/`; LlamaIndex 0.11.19 (geração), 0.11.20 (GPT-4o-mini) e 0.12.10 (demais); Ollama v0.5.7, inferida pela data das execuções (28/01 a 02/02/2025), pois a versão não foi registrada. Os `requirements.txt` de cada rodada estão em `pipeline/requirements/` e dentro de cada instantâneo de `proveniencia/`.

**Análise** (recálculo deste repositório): `requirements-analise.txt`.

## 6. Corpus

Os 16 PDFs são catálogos e manuais públicos do fabricante CM Comandos, coletados em outubro de 2024 nas páginas de produto do site. **Os PDFs não são redistribuídos aqui**, porque os termos de uso do site vedam a republicação sem autorização. `corpus/MANIFESTO.csv` registra, para cada arquivo usado no experimento, o nome, o número de páginas, o tamanho, o SHA-256 e a URL de origem; `corpus/baixar_corpus.py` baixa os arquivos para `corpus/pdfs/` (ignorada pelo Git), confere o SHA-256 de cada um e marca os que mudaram.

```bash
python corpus/baixar_corpus.py                # baixa e confere
python corpus/baixar_corpus.py --so-conferir  # só confere, sem gravar
python corpus/baixar_corpus.py --wayback      # tenta o Internet Archive se a URL de origem falhar
```

Em 08/12/2026, 14 dos 16 arquivos ainda respondiam nas URLs registradas com o mesmo SHA-256. Dois (`catalogo-perfection-sp.pdf` e `composition-modular-jun-24.pdf`) foram substituídos no site e não foram localizados com esses nomes; para eles o manifesto não tem URL, e o script os informa como `SEM URL`. O estudo não depende dos PDFs para o recálculo, porque os resultados brutos já trazem os trechos recuperados.

## 7. O que não está aqui e limitações declaradas no TCC

- Não há semente no gerador de conjuntos de testes nem repetição das rodadas: uma execução por modelo (Seções 3.5 e 3.7).
- O GPT-4o-mini gerou o conjunto de testes, foi um dos modelos avaliados e atuou como juiz, e o juiz único não foi validado (Seções 3.5 e 3.7).
- Os *prompts* das métricas traduzidos para o português e os índices vetoriais efetivamente usados nas rodadas (`cache_gpt_emb_small/` e o índice em memória do GPT-4o-mini) não foram publicados; `dados/persist/` é um índice construído com o mesmo código e os mesmos parâmetros (Apêndice B). O *prompt* completo recebido pelos modelos avaliados não foi salvo.
- Não há configuração registrada para o Llama 3.2 3B, nem as versões exatas dos modelos servidos pela LlamaAPI (Apêndice B).
- VRAM e latência foram observadas sem registro em *log* (Seções 3.4 e 4.3).
- O segmentador de sentenças do RAGAS usou as regras do inglês nas respostas em português, e uma parte dos contextos de referência do conjunto de testes está cortada no meio de palavra (Apêndice A e Seção 3.5).
- Os cadernos de `pipeline/` e `proveniencia/` são registro; reexecutá-los exige APIs pagas, e a LlamaAPI pode não oferecer mais os mesmos modelos.

**Mapa dos itens que o TCC declara ausentes** (o repositório não os traz, e o TCC diz que não existem; páginas impressas do TCC):

| # | O que não existe | Onde o TCC o declara | O que o repositório tem no lugar |
|---|---|---|---|
| 1 | *Prompts* das métricas traduzidos e cache de tradução (a tradução era gravada em cache local, fora do Git) | p. 32, 35, 49 e 60 | `pipeline/ragas_custom_2/` (o código que traduz) |
| 2 | Índices vetoriais efetivamente usados nas rodadas (`cache_gpt_emb_small/` e o índice em memória do GPT-4o-mini) | p. 35, 49 e 60 | `dados/persist/`, índice construído com o mesmo código e os mesmos parâmetros; `scripts/trechos_vs_indice.py` |
| 3 | *Prompt* completo recebido pelos modelos avaliados | p. 35 e 60 | os trechos recuperados, em cada CSV de resultado |
| 4 | Configuração de execução do Llama 3.2 3B ("Não registrado") | p. 34, 49 e 59 (Tabela B.2) | notebook da rodada em `proveniencia/03-llama3.2-3b_2025-01-17/`; sem arquivos parciais |
| 5 | Versões exatas dos modelos servidos pela LlamaAPI | p. 49 e 60 | os nomes usados nas chamadas, nos notebooks |
| 6 | Identificador dos pesos do Ollama (e a quantização Q4_K_M como registro) | p. 29 e 58 | `Ollama(model='deepseek-r1:8b')` e `'deepseek-r1:1.5b'` nos notebooks |
| 7 | Versão do Ollama (v0.5.7 é inferida pelas datas, 28/01 a 02/02/2025) | p. 58 (nota da Tabela B.1) | datas dos commits em `PROVENIENCIA.md` |
| 8 | Registro de VRAM (cerca de 5 GB no de 8B, cerca de 1 GB no de 1,5B), de latência (30 a 60 s e 5 a 10 s) e de mais de 300 *retries* | p. 29, 49 e 59 | `resultados/recontagem.json`, chave `tempo`: não há registro de tempo nos 22 commits |
| 9 | Sobreposição de 200 *tokens* entre trechos (não aferida), diretório do índice do GPT-4o-mini e causa da diferença de trechos | p. 28 e 59 | `resultados/numeros_tcc.json` (contagem das diferenças) |
| 10 | Sementes do gerador de conjuntos de testes e das chamadas aos modelos; temperaturas (são as padrão de cada integração, Tabela 3.1) | p. 31, 34 e 35 | semente do *bootstrap* em `scripts/calcular_numeros_tcc.py` (20261022) |
| 11 | Versão do `pypdf` ("não fixada", Tabela B.1) | p. 58 | `pipeline/requirements/` (não a traz) |
| 12 | Registro dos valores de memória de vídeo da Figura 2.2 (o de 16 GB em FP16 é a conta de 8 bilhões x 2 bytes) | p. 16 e 29 | |
| 13 | Inspeção sistemática das respostas (houve leitura exploratória de parte delas) | p. 25, 43 e 49 | as respostas inteiras, nos CSVs |
| 14 | Taxa de falsos positivos dos críticos de segurança (não estimada) | p. 43 | `contagens.seguranca_gpt` e `harmfulness_por_modelo` em `resultados/numeros_tcc.json` |
| 15 | Conferência da tradução dos *prompts* (só pontual) | p. 25, 32 e 48 | |

## 8. Proveniência

Os arquivos foram exportados, por *script*, de instantâneos do repositório de desenvolvimento (`github.com/joaorura/rag_eval`, que depois passou a abrigar outros estudos) e do repositório de escrita do TCC. `PROVENIENCIA.md` diz, arquivo a arquivo, de que commit e de que caminho cada um veio, com os SHA-256 de origem e de destino; `proveniencia/manifesto.json` traz o mesmo em forma de máquina e `SHA256SUMS` permite conferir os arquivos de `dados/`, `proveniencia/`, `resultados/` e `corpus/` depois de clonar (`sha256sum -c SHA256SUMS`). Os hashes de commit são informação, não endereço.

Os caminhos `c:\Users\...` (com o nome de usuário do sistema Windows) que aparecem em `dados/persist/` e nos cadernos, e os caminhos `d:\GitHub\rag_eval\data\...` que aparecem em 8 linhas de `dados/result_gpt4omini_deepseek-r1-1.5b.csv` (7) e `dados/result_gpt4omini_deepseek-r1-8b.csv` (1) e em 8 linhas de 5 CSVs parciais de `proveniencia/` (DeepSeek-R1 1.5B, lotes 1, 2, 4 e 5, e DeepSeek-R1 8B, lote 3), foram mantidos por fidelidade à origem; os CSVs não foram alterados.

## 9. Licenças

- **Código** (`scripts/`, `tests/`, `corpus/baixar_corpus.py`, `pipeline/`): Apache-2.0 (`LICENSE`). Os arquivos de `pipeline/ragas_custom_2/` (e de `pipeline/historico/`) são cópias modificadas do RAGAS, também Apache-2.0; ver `NOTICE`.
- **Dados produzidos pelo autor** (resultados dos modelos, escores, classificação do conjunto de testes, saídas das análises, tabelas e figuras): CC BY 4.0 (`LICENSE-DADOS.md`).
- **Trechos dos catálogos da CM Comandos**, presentes no conjunto de testes, nos CSVs de resultado e em `dados/persist/`, pertencem à CM Comandos, não são cobertos pela CC BY e estão aqui apenas para permitir a verificação do estudo; serão removidos a pedido do titular.

## 10. Como citar

PEREIRA, João Messias Lima. **Avaliação de LLMs Compactos em RAG Técnico em Português**. 2026. Trabalho de Conclusão de Curso – Instituto de Computação, Universidade Federal de Alagoas, Maceió, 2026.

Metadados legíveis por máquina em `CITATION.cff`.
