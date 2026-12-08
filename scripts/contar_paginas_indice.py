#!/usr/bin/env python3
"""Páginas do corpus que entraram no índice de referência (``dados/persist/docstore.json``).

Reproduz a afirmação da Subseção 3.5.1 do TCC: cada página dos 16 PDFs foi carregada pelo LlamaIndex como um
documento, e 57 das 58 páginas têm texto. Agrupa os nós do ``docstore`` pelo par (arquivo, página) e conta as
páginas e as que têm texto não vazio.

Uso:
    python scripts/contar_paginas_indice.py [--dados DIR] [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def contar(dados: Path) -> dict:
    nos = json.loads((dados / "persist" / "docstore.json").read_text(encoding="utf-8"))["docstore/data"]
    texto: dict[tuple[str, str], str] = defaultdict(str)
    for v in nos.values():
        d = v["__data__"]
        texto[(d["metadata"]["file_name"], d["metadata"]["page_label"])] += d.get("text") or ""
    sem_texto = sorted(f"{arq} (página {pag})" for (arq, pag), t in texto.items() if not t.strip())
    return {"nos": len(nos), "arquivos": len({a for a, _ in texto}), "paginas": len(texto),
            "paginas_com_texto": len(texto) - len(sem_texto), "paginas_sem_texto": sem_texto}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dados", default=os.environ.get("RAG_EVAL_DIR", str(RAIZ / "dados")))
    ap.add_argument("--json", action="store_true", help="saída em JSON")
    args = ap.parse_args(argv)
    r = contar(Path(args.dados))
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
    else:
        print(f"{r['paginas']} páginas em {r['arquivos']} PDFs ({r['nos']} nós no índice); "
              f"{r['paginas_com_texto']} com texto; sem texto: {', '.join(r['paginas_sem_texto']) or 'nenhuma'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
