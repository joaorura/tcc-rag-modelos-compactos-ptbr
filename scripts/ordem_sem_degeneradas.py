#!/usr/bin/env python3
"""Ordem dos modelos pela média das 14 métricas, sem as amostras degeneradas (Seção 4.1.1 do TCC, p. 37).

Uso:
    python scripts/ordem_sem_degeneradas.py [--dados DIR] [--json]

A média das 14 métricas é a do ranking do Capítulo 4: média simples das 14 métricas em que o maior valor é
melhor, cada uma com a média do modelo sobre as amostras que entram. Aqui o ranking é refeito em três
conjuntos de amostras:

* todas as 132;
* sem as 27 amostras cujos contextos de referência somam menos de 60 caracteres;
* sem as 56 amostras do critério mais amplo (as 27 mais as 41 cujo primeiro contexto começa com letra
  minúscula, isto é, em meio de palavra).

O texto afirma que, sem as 27, a ordem se mantém e que, sem as 56, só o Mixtral 8x7B e o Llama 3.2 3B trocam
de posição. A definição das 27 e das 56 é a de ``contar_classificacao_testset.py`` (Seção 3.5).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calcular_numeros_tcc as C  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
TESTSET = "testset_openai_4omini.jsonl"


def indices_degenerados(dados: Path) -> tuple[list[int], list[int]]:
    """``(soma_abaixo_de_60, criterio_amplo)``: posições (base 0) no conjunto de testes."""
    with open(dados / TESTSET, encoding="utf-8") as f:
        ts = [json.loads(l) for l in f if l.strip()]
    soma60 = [i for i, r in enumerate(ts) if sum(len(c) for c in r["reference_contexts"]) < 60]
    minuscula = [i for i, r in enumerate(ts) if r["reference_contexts"][0][:1].islower()]
    return soma60, sorted(set(soma60) | set(minuscula))


def ranking(X: np.ndarray, excluir: list[int]) -> dict:
    n = X.shape[1]
    fora = set(excluir)
    manter = [i for i in range(n) if i not in fora]
    m14 = C.agg(C.point_means(X, manter), C.HIGH14)
    ordem = [C.MK[i] for i in np.argsort(-m14)]
    return {"amostras": len(manter), "ordem": ordem, "media14": {k: C.r4(m14[C.MI[k]]) for k in C.MK}}


def calcular(dados: Path) -> dict:
    X = C.carregar(str(dados))[0]
    soma60, amplo = indices_degenerados(dados)
    saida = {"todas": ranking(X, []), "sem_27": ranking(X, soma60), "sem_56": ranking(X, amplo)}
    base = saida["todas"]["ordem"]
    for k in ("sem_27", "sem_56"):
        o = saida[k]["ordem"]
        saida[k]["mantem_ordem"] = o == base
        saida[k]["trocam"] = sorted(m for m, a in zip(o, base) if m != a)
    saida["n_degeneradas"] = {"soma_abaixo_de_60": len(soma60), "criterio_amplo": len(amplo)}
    return saida


def formatar(r: dict) -> str:
    nomes = {k: nome for k, nome, _ in C.MODELS}
    linhas = [f"degeneradas: soma dos contextos < 60 caracteres = {r['n_degeneradas']['soma_abaixo_de_60']}; "
              f"critério amplo = {r['n_degeneradas']['criterio_amplo']}"]
    for k, rotulo in (("todas", "todas as amostras"), ("sem_27", "sem as 27"), ("sem_56", "sem as 56")):
        d = r[k]
        linhas.append(f"\n{rotulo} (n={d['amostras']}):")
        for pos, m in enumerate(d["ordem"], 1):
            linhas.append(f"  {pos}. {nomes[m]:<18} {d['media14'][m]:.4f}")
        if k != "todas":
            trocas = ", ".join(nomes[m] for m in d["trocam"])
            linhas.append("  ordem igual à de todas as amostras" if d["mantem_ordem"] else f"  posições trocadas: {trocas}")
    return "\n".join(linhas)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dados", default=os.environ.get("RAG_EVAL_DIR", str(RAIZ / "dados")))
    ap.add_argument("--json", action="store_true", help="saída em JSON")
    args = ap.parse_args(argv)
    r = calcular(Path(args.dados))
    print(json.dumps(r, ensure_ascii=False, indent=1) if args.json else formatar(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
