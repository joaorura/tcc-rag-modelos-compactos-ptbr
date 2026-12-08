#!/usr/bin/env python3
"""Trechos recuperados em cada rodada x nós do índice de referência (``dados/persist/``).

Recalcula a contagem do último item do Apêndice B ("trechos idênticos a todos os distintos recuperados na
rodada do GPT-4o-mini e a 45 dos 49 distintos recuperados nas demais"). Para cada um dos seis CSVs de
resultado, junta os trechos recuperados (coluna ``retrieved_contexts``) de todas as linhas, conta os
distintos e quantos têm texto exatamente igual ao de um nó de ``persist/docstore.json``.

Origem: promovido da seção "M1" de ``verificacao_banca.py`` (auditoria de 22/10/2026), sem mudar o
critério; aqui só com a biblioteca padrão. A lógica original contava também tokens por trecho (``tiktoken``),
que não entra no número do texto e foi omitida.

Uso:
    python scripts/trechos_vs_indice.py [--dados DIR] [--json]
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
csv.field_size_limit(10 ** 9)
MODELOS = [
    ("gpt", "GPT-4o-mini", "result_gpt4omini_gpt4omini.csv"),
    ("l3b", "Llama 3.2 3B", "result_gpt4omini_llama3.2_3b.csv"),
    ("mix", "Mixtral 8x7B", "result_gpt4omini_mixtral-8x7b-instruct.csv"),
    ("ds8", "DeepSeek-R1 8B", "result_gpt4omini_deepseek-r1-8b.csv"),
    ("l1b", "Llama 3.2 1B", "result_gpt4omini_llama3.2_1b.csv"),
    ("ds15", "DeepSeek-R1 1.5B", "result_gpt4omini_deepseek-r1-1.5b.csv"),
]


def dir_dados(arg: str | None = None) -> Path:
    return Path(arg or os.environ.get("RAG_EVAL_DIR") or RAIZ / "dados")


def nos_do_indice(dados: Path) -> set[str]:
    ds = json.loads((dados / "persist" / "docstore.json").read_text(encoding="utf-8"))
    return {v["__data__"]["text"] for v in ds["docstore/data"].values()}


def contar(dados: Path) -> dict:
    nos = nos_do_indice(dados)
    saida = {"nos_do_indice": len(nos), "modelos": {}}
    for chave, nome, arq in MODELOS:
        with open(dados / arq, encoding="utf-8", newline="") as f:
            distintos = {t for r in csv.DictReader(f) for t in ast.literal_eval(r["retrieved_contexts"])}
        saida["modelos"][chave] = {"nome": nome, "trechos_distintos": len(distintos),
                                   "identicos_a_nos_do_indice": sum(t in nos for t in distintos)}
    return saida


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = contar(dir_dados(a.dados))
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0
    print(f"nós do índice de referência (persist/): {r['nos_do_indice']}")
    for m in r["modelos"].values():
        print(f"  {m['nome']:<18} trechos distintos {m['trechos_distintos']:>3}, idênticos a nós do índice: "
              f"{m['identicos_a_nos_do_indice']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
