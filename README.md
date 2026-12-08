# tcc-rag-modelos-compactos-ptbr

Dados, código e análises do TCC **"Avaliação de LLMs Compactos em RAG Técnico em Português"** (João Messias Lima Pereira, IC/UFAL, 2026).

## 1. O que é

O estudo escolhe modelos de linguagem compactos (1 a 8 bilhões de parâmetros) e mede o desempenho deles como geradores de resposta em um sistema RAG (*Retrieval-Augmented Generation*) sobre documentos técnicos em português. Seis modelos geradores rodam no mesmo *pipeline*: Llama 3.2 1B e 3B, DeepSeek-R1 1,5B e 8B (versões destiladas), Mixtral 8x7B e GPT-4o-mini. A avaliação usa 132 amostras (128 perguntas distintas) geradas automaticamente a partir de 16 PDFs e 17 métricas do RAGAS 0.2.3, com o GPT-4o-mini como juiz. A execução local é um atributo de parte dos modelos (os DeepSeek-R1 rodaram no Ollama), não o tema do estudo.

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
scripts/       recálculo dos números, tabelas, figuras e recontagens
tests/         testes que ligam o recálculo aos resultados congelados (e, com os fontes do TCC, ao texto)
resultados/    saídas congeladas: números (JSON), tabelas em Markdown, figuras e recontagens
```

## 3. Mapa TCC → arquivo → comando

| No TCC | Arquivo | Comando |
|---|---|---|
| Seção 3.3 (corpus, 16 PDFs, 58 páginas) | `corpus/MANIFESTO.csv` | `python corpus/baixar_corpus.py --so-conferir` |
| Seção 3.5 (conjunto de testes) | `dados/testset_openai_4omini.jsonl`, `dados/classificacao_testset.csv`, `dados/anotacoes/` | `python scripts/contar_classificacao_testset.py` |
| Seção 3.6 e Apêndice A (RAGAS em português) | `pipeline/ragas_custom_2/`, `pipeline/util.py` (função `import_ragas_custom()`) | |
| Seção 3.7 (protocolo, *bootstrap*) | `scripts/calcular_numeros_tcc.py` | `python scripts/calcular_numeros_tcc.py --saida saida/numeros.json` |
| Tabelas 4.1, 4.2 e 4.3 | `resultados/tabelas/` | `python scripts/imprimir_tabelas.py --json saida/numeros.json` |
| Figuras 4.1, 4.2 e 4.3 | `resultados/figuras/` | `python scripts/gerar_figuras_rag.py --dados dados --saida saida/figuras` |
| Figura 2.4 (exemplo de fidelidade) | linha 76 (base 0) de `dados/testset_openai_4omini.jsonl` e a resposta do GPT-4o-mini em `dados/result_gpt4omini_gpt4omini.csv` | |
| Zeros da relevância da resposta (Seção 3.7) | `scripts/relevancia_sem_zeros.py` | `python scripts/relevancia_sem_zeros.py` |
| Referências sem resposta, contextos cortados, idioma, lotes (3.5, 4.1, Apêndice B) | `scripts/recontar_amostras.py` | `python scripts/recontar_amostras.py` |
| Tabela B.1 (versões de *software*) | `pipeline/requirements/` | |
| Tabela B.2 (*timeout*, *workers*, lotes) | `proveniencia/` (notebooks e CSVs parciais por rodada) | `python scripts/recontar_amostras.py` |
| Apêndice B, último item (índice de referência) | `dados/persist/` | `python scripts/trechos_vs_indice.py` |

## 4. Como reproduzir os números (sem API, cerca de 1 minuto)

Python 3.12.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-analise.txt
mkdir -p saida
python scripts/calcular_numeros_tcc.py --saida saida/numeros.json    # cerca de 3 s; compara com resultados/numeros_tcc.json
python scripts/imprimir_tabelas.py --json saida/numeros.json         # Tabelas 4.1 a 4.3
python scripts/gerar_figuras_rag.py --dados dados --saida saida/figuras
pytest -q
```

Sem `TCC_DIR`, 25 testes passam (reprodução, classificação do conjunto, corpus e proveniência) e 114 são pulados, os que ancoram cada número no texto do TCC. Com os fontes do TCC em `TCC_DIR`, passam os 139. Para rodar também esses, aponte `TCC_DIR` para a pasta com os fontes `.tex` do TCC (`TCC_DIR=/caminho/TCC pytest -q`).

Especificação estatística, em resumo: as linhas dos seis CSVs são pareadas por pergunta, referência e ordem de ocorrência; o *bootstrap* é pareado por pergunta (128 perguntas distintas), com 10.000 reamostragens e `numpy.random.default_rng(20261022)`; os intervalos de confiança são os percentis 2,5 e 97,5; a diferença entre dois modelos usa só as amostras em que ambos têm valor. Os testes comparam o recálculo com `resultados/numeros_tcc.json` (inteiros exatos, reais com tolerância de 1e-9); outra versão do NumPy pode mudar o sorteio, e por isso `requirements-analise.txt` fixa as versões.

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

## 8. Proveniência

Os arquivos foram exportados, por *script*, de instantâneos do repositório de desenvolvimento (`github.com/joaorura/rag_eval`, que depois passou a abrigar outros estudos) e do repositório de escrita do TCC. `PROVENIENCIA.md` diz, arquivo a arquivo, de que commit e de que caminho cada um veio, com os SHA-256 de origem e de destino; `proveniencia/manifesto.json` traz o mesmo em forma de máquina e `SHA256SUMS` permite conferir os arquivos de `dados/`, `proveniencia/`, `resultados/` e `corpus/` depois de clonar (`sha256sum -c SHA256SUMS`). Os hashes de commit são informação, não endereço.

Os caminhos `c:\Users\...` que aparecem em `dados/persist/` e nos cadernos foram mantidos por fidelidade à origem.

## 9. Licenças

- **Código** (`scripts/`, `tests/`, `corpus/baixar_corpus.py`, `pipeline/`): Apache-2.0 (`LICENSE`). Os arquivos de `pipeline/ragas_custom_2/` (e de `pipeline/historico/`) são cópias modificadas do RAGAS, também Apache-2.0; ver `NOTICE`.
- **Dados produzidos pelo autor** (resultados dos modelos, escores, classificação do conjunto de testes, saídas das análises, tabelas e figuras): CC BY 4.0 (`LICENSE-DADOS.md`).
- **Trechos dos catálogos da CM Comandos**, presentes no conjunto de testes, nos CSVs de resultado e em `dados/persist/`, pertencem à CM Comandos, não são cobertos pela CC BY e estão aqui apenas para permitir a verificação do estudo; serão removidos a pedido do titular.

## 10. Como citar

PEREIRA, João Messias Lima. **Avaliação de LLMs Compactos em RAG Técnico em Português**. 2026. Trabalho de Conclusão de Curso – Instituto de Computação, Universidade Federal de Alagoas, Maceió, 2026.

Metadados legíveis por máquina em `CITATION.cff`.
