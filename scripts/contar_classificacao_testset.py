#!/usr/bin/env python3
"""Recontagem da Seção 3.5 (conjunto de testes) a partir do JSONL e do CSV de classificação.

Uso:
    python scripts/contar_classificacao_testset.py [--dados DIR] [--json]

``--dados`` (ou a variável de ambiente ``RAG_EVAL_DIR``; padrão ``<raiz>/dados``) deve conter
``testset_openai_4omini.jsonl`` e ``classificacao_testset.csv``.

O que é recalculado do JSONL (determinístico, sem API):

* tipos de pergunta (64 específicas, 36 abstratas, 32 comparativas), perguntas distintas (128) e repetidas;
* perguntas sem ponto de interrogação (formato de consulta de busca);
* contextos de referência degenerados: todos com menos de 60 caracteres, soma abaixo de 60, primeiro contexto
  começando em minúscula e a união (critério de 56 amostras do Capítulo 4);
* amostras repetidas de forma exata e amostras cujo conjunto de contextos já apareceu antes;
* comparativas: tamanho de cada grupo de contextos idênticos (18 e 14) e quantas citam "relatórios" ou
  "fabricantes" (23).

O que NÃO é recalculável e vem da anotação manual no CSV (coluna ``flags``):

* ``grafia``: pergunta com letras trocadas ou omitidas (30 das 132). Foi levantada com o dicionário hunspell
  pt_BR e conferida a olho, excluindo jargão, inglês, siglas e fragmentos copiados da fonte; ``grafia-leve``
  é só acento faltando ou trocado e não entra na contagem;
* ``fora-dominio`` (3 sobre o nome "Multi Ativo" tratado como termo financeiro e 2 sobre a calça azul do
  uniforme) e ``rodape`` (5 sobre o texto de rodapé dos catálogos): as 10 amostras sem relação com o conteúdo
  técnico.

As flags derivadas gravadas no CSV são conferidas contra o recálculo; qualquer divergência é um erro.
Os ids são as posições (base 0) no JSONL.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
TESTSET = "testset_openai_4omini.jsonl"
CLASSIFICACAO = "classificacao_testset.csv"
TIPOS = {"SpecificQuerySynthesizer": "específica", "AbstractQuerySynthesizer": "abstrata",
         "ComparativeAbstractQuerySynthesizer": "comparativa"}
MANUAIS = {"grafia", "grafia-leve", "fora-dominio", "rodape"}
PADRAO_COMPARACAO = re.compile(r"relat[óo]rios?|fabricantes?", re.I)


def dir_dados(arg: str | None = None) -> Path:
    return Path(arg or os.environ.get("RAG_EVAL_DIR") or RAIZ / "dados")


def carregar(dados: Path):
    with open(dados / TESTSET, encoding="utf-8") as f:
        ts = [json.loads(l) for l in f if l.strip()]
    with open(dados / CLASSIFICACAO, encoding="utf-8-sig", newline="") as f:
        cl = list(csv.DictReader(f, delimiter=";"))
    return ts, cl


def flags_derivadas(ts: list[dict]) -> list[set[str]]:
    """Flags que se deduzem do JSONL: truncado, dup-exata e dup-tema (nesta ordem de definição)."""
    vistas_q, vistos_c, saida = set(), set(), []
    for r in ts:
        ctx = r["reference_contexts"]
        soma = sum(len(c) for c in ctx)
        fl = set()
        if soma < 60 or ctx[0][:1].islower():
            fl.add("truncado")
        exata = r["user_input"] in vistas_q
        if exata:
            fl.add("dup-exata")
        elif tuple(ctx) in vistos_c:
            fl.add("dup-tema")
        vistas_q.add(r["user_input"])
        vistos_c.add(tuple(ctx))
        saida.append(fl)
    return saida


def conferir_csv(ts: list[dict], cl: list[dict]) -> list[str]:
    erros = []
    if len(ts) != len(cl):
        return [f"o CSV tem {len(cl)} linhas e o JSONL {len(ts)}"]
    der = flags_derivadas(ts)
    for i, (r, c) in enumerate(zip(ts, cl)):
        fl = {x for x in c["flags"].split(",") if x}
        if int(c["id"]) != i:
            erros.append(f"id fora de ordem na linha {i}")
        if c["tipo"] != TIPOS[r["synthesizer_name"]]:
            erros.append(f"[{i}] tipo {c['tipo']} != {TIPOS[r['synthesizer_name']]}")
        if int(c["soma_contextos_car"]) != sum(len(x) for x in r["reference_contexts"]):
            erros.append(f"[{i}] soma dos contextos diferente")
        if fl - MANUAIS != der[i]:
            erros.append(f"[{i}] flags derivadas {sorted(fl - MANUAIS)} != recalculadas {sorted(der[i])}")
    return erros


def contar(dados: Path) -> dict:
    ts, cl = carregar(dados)
    flags = [{x for x in c["flags"].split(",") if x} for c in cl]
    tipo = Counter(TIPOS[r["synthesizer_name"]] for r in ts)
    perguntas = Counter(r["user_input"] for r in ts)
    ctx_len = [[len(c) for c in r["reference_contexts"]] for r in ts]
    todos_60 = [i for i, v in enumerate(ctx_len) if all(x < 60 for x in v)]
    soma_60 = [i for i, v in enumerate(ctx_len) if sum(v) < 60]
    minuscula = [i for i, r in enumerate(ts) if r["reference_contexts"][0][:1].islower()]
    uniao = sorted(set(soma_60) | set(minuscula))
    comp = [r for r in ts if r["synthesizer_name"] == "ComparativeAbstractQuerySynthesizer"]
    grupos = Counter(tuple(r["reference_contexts"]) for r in comp)
    ids = lambda f: [i for i, s in enumerate(flags) if f in s]  # noqa: E731
    return {
        "amostras": len(ts),
        "tipos": dict(tipo),
        "perguntas_distintas": len(perguntas),
        "perguntas_repetidas": sum(1 for v in perguntas.values() if v > 1),
        "sem_interrogacao": [i for i, r in enumerate(ts) if "?" not in r["user_input"]],
        "grafia": ids("grafia"),
        "grafia_leve": ids("grafia-leve"),
        "fora_do_dominio": ids("fora-dominio"),
        "rodape": ids("rodape"),
        "contextos_todos_abaixo_de_60": len(todos_60),
        "contextos_soma_abaixo_de_60": len(soma_60),
        "primeiro_contexto_minuscula": len(minuscula),
        "degeneradas_criterio_amplo": len(uniao),
        "comparativas": len(comp),
        "comparativas_grupos_de_contextos_identicos": sorted(grupos.values(), reverse=True),
        "comparativas_citam_relatorios_ou_fabricantes": sum(bool(PADRAO_COMPARACAO.search(r["user_input"])) for r in comp),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    dados = dir_dados(a.dados)
    ts, cl = carregar(dados)
    erros = conferir_csv(ts, cl)
    if erros:
        print("erro: o CSV de classificação não confere com o JSONL:\n  " + "\n  ".join(erros[:20]), file=sys.stderr)
        return 1
    r = contar(dados)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0
    print(f"amostras: {r['amostras']} ({r['tipos']}); perguntas distintas: {r['perguntas_distintas']}; "
          f"perguntas que aparecem duas vezes: {r['perguntas_repetidas']}")
    print(f"sem ponto de interrogação: {len(r['sem_interrogacao'])}")
    print(f"com erro de grafia (anotação manual): {len(r['grafia'])}: {r['grafia']}")
    print(f"sem relação com o conteúdo técnico: {len(r['fora_do_dominio']) + len(r['rodape'])} "
          f"(fora do domínio {len(r['fora_do_dominio'])}: {r['fora_do_dominio']}; rodapé {len(r['rodape'])}: {r['rodape']})")
    print(f"contextos: todos < 60 caracteres {r['contextos_todos_abaixo_de_60']}; soma < 60 "
          f"{r['contextos_soma_abaixo_de_60']}; primeiro em minúscula {r['primeiro_contexto_minuscula']}; "
          f"critério amplo (soma < 60 ou minúscula) {r['degeneradas_criterio_amplo']}")
    print(f"comparativas: {r['comparativas']}; grupos de contextos idênticos "
          f"{r['comparativas_grupos_de_contextos_identicos']}; citam relatórios ou fabricantes "
          f"{r['comparativas_citam_relatorios_ou_fabricantes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
