"""Relevância da resposta: zeros por modelo e diferença para o GPT-4o-mini sem as amostras zeradas.

No RAGAS 0.2.3 a relevância da resposta é multiplicada por ``int(not committal)``: basta uma das
gerações do juiz marcar a resposta como evasiva (``noncommittal``) para a nota virar exatamente 0
(``ragas/metrics/_answer_relevance.py``, linhas 114 e 122). Este script (i) conta os zeros por modelo e
(ii) refaz a diferença de média para o GPT-4o-mini usando só as amostras em que os dois modelos têm
relevância > 0, com IC de 95% por *bootstrap* pareado por pergunta (as 132 amostras vêm de um número
menor de perguntas; reamostrar a pergunta preserva a dependência entre as amostras dela).

Uso:
    RAG_EVAL_DIR=dados \
        python scripts/relevancia_sem_zeros.py

Dados: ``RAG_EVAL_DIR`` (padrão ``<raiz do repositório>/dados``), com ``testset_openai_4omini.jsonl`` e
``result_gpt4omini_<modelo>.csv``. Semente fixa (``SEMENTE``) e 10.000 reamostragens: a saída é determinística.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DADOS = Path(os.environ.get("RAG_EVAL_DIR", Path(__file__).resolve().parents[1] / "dados"))
SEMENTE = 20261022  # a mesma do bootstrap do Capítulo 4 (calcular_numeros_tcc.py)
REAMOSTRAGENS = 10000
# (chave, nome no texto, sufixo do CSV)
MODELOS = [
    ("gpt", "GPT-4o-mini", "gpt4omini"),
    ("l3b", "Llama 3.2 3B", "llama3.2_3b"),
    ("mix", "Mixtral 8x7B", "mixtral-8x7b-instruct"),
    ("ds8", "DeepSeek-R1 8B", "deepseek-r1-8b"),
    ("l1b", "Llama 3.2 1B", "llama3.2_1b"),
    ("ds15", "DeepSeek-R1 1.5B", "deepseek-r1-1.5b"),
]
NOMES = {k: nome for k, nome, _ in MODELOS}


def rotulo_dados(dados: Path) -> str:
    """Caminho impresso na saída: relativo à raiz do repositório quando está dentro dela; fora dela, só o nome da pasta."""
    raiz = Path(__file__).resolve().parents[1]
    absoluto = Path(os.path.abspath(dados))
    try:
        return absoluto.relative_to(raiz).as_posix()
    except ValueError:
        return absoluto.name


def carregar(dados: Path | None = None):
    """Alinha a relevância de cada modelo às amostras do conjunto de testes canônico.

    Devolve ``(AR, perguntas)``: ``AR`` é um DataFrame (uma linha por amostra, uma coluna por modelo) e
    ``perguntas`` a lista do texto da pergunta de cada linha. O pareamento usa (pergunta, referência,
    ocorrência), porque há pares repetidos.
    """
    d0 = Path(dados) if dados else DADOS
    canon = [json.loads(linha) for linha in open(d0 / "testset_openai_4omini.jsonl", encoding="utf-8")]
    ocorr: Counter = Counter()
    chaves = []
    for r in canon:
        k = (r["user_input"], r["reference"])
        chaves.append((*k, ocorr[k]))
        ocorr[k] += 1
    pos = {k: i for i, k in enumerate(chaves)}
    ar = pd.DataFrame(np.nan, index=range(len(chaves)), columns=[m[0] for m in MODELOS])
    for chave, _, sufixo in MODELOS:
        df = pd.read_csv(d0 / f"result_gpt4omini_{sufixo}.csv")
        o: Counter = Counter()
        for _, linha in df.iterrows():
            kk = (linha.user_input, linha.reference)
            ar.loc[pos[(*kk, o[kk])], chave] = linha.answer_relevancy
            o[kk] += 1
    return ar, [k[0] for k in chaves]


def zeros_por_modelo(ar: pd.DataFrame) -> dict[str, int]:
    """Número de amostras com relevância exatamente 0, por modelo."""
    return {k: int((ar[k] == 0).sum()) for k in ar.columns}


def ic_diferenca(ar: pd.DataFrame, perguntas: list[str], modelo: str, mascara: np.ndarray | None = None,
                 referencia: str = "gpt"):
    """Diferença de média (modelo - referência) e IC 95% por bootstrap pareado por pergunta.

    ``mascara`` seleciona as amostras que entram (padrão: todas com os dois valores definidos). Devolve
    ``(diferença, (inferior, superior), n)``.
    """
    n = len(perguntas)
    ident = {q: i for i, q in enumerate(dict.fromkeys(perguntas))}
    cl = np.array([ident[q] for q in perguntas])
    c = len(ident)
    rng = np.random.default_rng(SEMENTE)
    sorteio = rng.integers(0, c, size=(REAMOSTRAGENS, c))
    cont = np.stack([np.bincount(s, minlength=c) for s in sorteio]).astype(float)
    pesos = cont[:, cl]
    x, y = ar[modelo].values, ar[referencia].values
    base = np.isfinite(x) & np.isfinite(y)
    m = base if mascara is None else (base & mascara)
    d = x - y
    w = pesos * m.astype(float)
    est = (w @ np.nan_to_num(d)) / w.sum(1)
    inf, sup = np.percentile(est, [2.5, 97.5])
    return float(d[m].mean()), (float(inf), float(sup)), int(m.sum())


def ic_sem_zeros(ar: pd.DataFrame, perguntas: list[str]) -> dict[str, tuple[float, tuple[float, float], int]]:
    """IC da diferença para o GPT-4o-mini só nas amostras em que o modelo e o GPT-4o-mini têm relevância > 0."""
    g = ar["gpt"].values
    saida = {}
    for k in ar.columns:
        if k == "gpt":
            continue
        x = ar[k].values
        saida[k] = ic_diferenca(ar, perguntas, k, mascara=(x != 0) & (g != 0))
    return saida


def main() -> None:
    ar, perguntas = carregar()
    n = len(ar)
    print(f"dados: {rotulo_dados(DADOS)} | amostras: {n} | perguntas distintas: {len(set(perguntas))} | "
          f"semente {SEMENTE}, {REAMOSTRAGENS} reamostragens")
    print("\nZeros da relevância da resposta por modelo:")
    for k, z in zeros_por_modelo(ar).items():
        print(f"  {NOMES[k]:<18} {z:>3} de {n} ({100 * z / n:.1f}%)")
    print("\nDiferença para o GPT-4o-mini (modelo - GPT-4o-mini), IC 95% por bootstrap pareado por pergunta:")
    for k in ar.columns:
        if k == "gpt":
            continue
        p, (lo, hi), nn = ic_diferenca(ar, perguntas, k)
        print(f"  {NOMES[k]:<18} todas (n={nn:>3}): {p:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("\nSó amostras com os dois valores > 0:")
    for k, (p, (lo, hi), nn) in ic_sem_zeros(ar, perguntas).items():
        incl = "inclui 0" if lo <= 0 <= hi else "exclui 0"
        print(f"  {NOMES[k]:<18} n={nn:>3}: {p:+.3f} [{lo:+.3f}, {hi:+.3f}] ({incl})")


if __name__ == "__main__":
    main()
