#!/usr/bin/env python3
"""Coincidência por amostra entre duas rodadas de 2025 (Seção 3.7.4 do TCC, p. 36).

Uso:
    python scripts/concordancia_entre_rodadas.py [--dados DIR] [--json]

O texto diz que, nas 131 amostras em que as cinco rodadas de 2025 (Llama 3.2 3B e 1B, Mixtral 8x7B,
DeepSeek-R1 8B e 1.5B) receberam os mesmos trechos, a precisão do contexto (``context_precision``), que não
depende da resposta gerada, funciona como réplica do julgamento do juiz: a média variou de 0,588 a 0,618 entre
as rodadas e, entre duas rodadas quaisquer, o valor por amostra coincidiu em 90% a 95% das amostras.

Este script recalcula as duas coisas: seleciona as amostras em que os trechos recuperados são idênticos, em
ordem e conteúdo, nos cinco modelos e, para cada um dos 10 pares de rodadas, mede a fração dessas amostras com
o mesmo valor de ``context_precision``. Os valores são médias de frações de 0 a 1 gravadas com ruído de ponto
flutuante, de modo que "o mesmo valor" é ``|a - b| <= 1e-6`` (com igualdade bit a bit a faixa cairia para
0,863 a 0,931 por esse ruído, sem mudar o que se quer dizer). Se uma das duas for ``NaN``, a amostra não
coincide, salvo se as duas forem ``NaN``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calcular_numeros_tcc as C  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
METRICA = "context_precision"
TOLERANCIA = 1e-6
RODADAS_2025 = ["l3b", "mix", "ds8", "l1b", "ds15"]


def calcular(dados: Path) -> dict:
    X, _, CTX, *_ = C.carregar(str(dados))
    n = X.shape[1]
    iguais = [i for i in range(n) if all(CTX[C.MI[k]][i] == CTX[C.MI[RODADAS_2025[0]]][i] for k in RODADAS_2025[1:])]
    j = C.J[METRICA]
    pares = {}
    for a, b in itertools.combinations(RODADAS_2025, 2):
        x, y = X[C.MI[a], iguais, j], X[C.MI[b], iguais, j]
        coincide = (np.abs(x - y) <= TOLERANCIA) | (np.isnan(x) & np.isnan(y))
        pares[f"{a}-{b}"] = {"coincidem": int(coincide.sum()), "fracao": C.r4(coincide.mean())}
    medias = {k: C.r4(np.nanmean(X[C.MI[k], iguais, j])) for k in RODADAS_2025}
    fr = [p["fracao"] for p in pares.values()]
    return {"metrica": METRICA, "tolerancia": TOLERANCIA, "amostras_com_trechos_iguais": len(iguais),
            "media_por_rodada": medias, "media_min_max": [min(medias.values()), max(medias.values())],
            "pares": pares, "fracao_min_max": [min(fr), max(fr)]}


def formatar(r: dict) -> str:
    nomes = {k: nome for k, nome, _ in C.MODELS}
    linhas = [f"{r['metrica']} nas {r['amostras_com_trechos_iguais']} amostras com trechos idênticos nas cinco rodadas de 2025 "
              f"(coincidência: |a - b| <= {r['tolerancia']:g})", "média por rodada:"]
    linhas += [f"  {nomes[k]:<18} {v:.4f}" for k, v in r["media_por_rodada"].items()]
    lo, hi = r["media_min_max"]
    linhas.append(f"  faixa: {lo:.3f} a {hi:.3f}")
    linhas.append("coincidência por amostra entre pares de rodadas:")
    for par, d in r["pares"].items():
        a, b = par.split("-")
        linhas.append(f"  {nomes[a]} x {nomes[b]}: {d['coincidem']} de {r['amostras_com_trechos_iguais']} ({d['fracao']:.3f})")
    lo, hi = r["fracao_min_max"]
    linhas.append(f"  faixa: {lo:.3f} a {hi:.3f}")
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
