"""Sempre roda (sem TCC_DIR): o recálculo a partir de ``dados/`` reproduz as saídas congeladas em ``resultados/``.

``resultados/numeros_tcc.json`` guarda todos os números do Capítulo 4, da Conclusão e do Resumo do TCC. Este
teste recalcula tudo com ``scripts/calcular_numeros_tcc.py`` (bootstrap pareado por pergunta, 10.000
reamostragens, semente 20261022) e compara: inteiros e textos exatos, reais com tolerância de 1e-9, ignorando
``meta.dados`` só no cotejo geral; o teste dedicado confere que o caminho gravado é relativo (``dados``), nunca
absoluto, também quando se aponta para uma pasta de dados fora do repositório.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
DADOS = Path(os.environ.get("RAG_EVAL_DIR", RAIZ / "dados"))
RES = RAIZ / "resultados"


def _carregar(nome: str):
    spec = importlib.util.spec_from_file_location(nome, RAIZ / "scripts" / f"{nome}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nome] = mod
    spec.loader.exec_module(mod)
    return mod


CALC = _carregar("calcular_numeros_tcc")
IMPR = _carregar("imprimir_tabelas")
REL = _carregar("relevancia_sem_zeros")
REC = _carregar("recontar_amostras")


def diferencas(esperado, obtido, caminho="", tol=1e-9):
    """Lista de diferenças entre duas estruturas JSON (reais com tolerância, o resto exato)."""
    if isinstance(esperado, dict) and isinstance(obtido, dict):
        out = []
        for k in sorted(set(esperado) | set(obtido)):
            if caminho == "meta" and k == "dados":
                continue
            if k not in esperado or k not in obtido:
                out.append(f"{caminho}/{k}: só em um dos lados")
            else:
                out += diferencas(esperado[k], obtido[k], f"{caminho}/{k}" if caminho else k, tol)
        return out
    if isinstance(esperado, list) and isinstance(obtido, list):
        if len(esperado) != len(obtido):
            return [f"{caminho}: tamanhos {len(esperado)} != {len(obtido)}"]
        return [d for i, (a, b) in enumerate(zip(esperado, obtido)) for d in diferencas(a, b, f"{caminho}[{i}]", tol)]
    if isinstance(esperado, bool) or isinstance(obtido, bool) or isinstance(esperado, int) and isinstance(obtido, int):
        return [] if esperado == obtido else [f"{caminho}: {esperado!r} != {obtido!r}"]
    if isinstance(esperado, (int, float)) and isinstance(obtido, (int, float)):
        return [] if math.isclose(esperado, obtido, rel_tol=tol, abs_tol=tol) else [f"{caminho}: {esperado!r} != {obtido!r}"]
    return [] if esperado == obtido else [f"{caminho}: {esperado!r} != {obtido!r}"]


@pytest.fixture(scope="module")
def recalculo() -> dict:
    return json.loads(CALC.para_json(CALC.calcular(str(DADOS))))


@pytest.fixture(scope="module")
def congelado() -> dict:
    return json.loads((RES / "numeros_tcc.json").read_text(encoding="utf-8"))


def test_recalculo_igual_ao_json_congelado(recalculo, congelado):
    dif = diferencas(congelado, recalculo)
    assert not dif, "recálculo diverge do JSON congelado (versão de numpy/scipy ou langdetect?):\n  " + "\n  ".join(dif[:15])


def test_json_congelado_tem_o_tamanho_do_estudo(congelado):
    assert congelado["meta"]["n_amostras"] == 132 and congelado["meta"]["n_perguntas_distintas"] == 128
    assert congelado["meta"]["B"] == 10000 and congelado["meta"]["SEED"] == 20261022
    assert congelado["meta"]["dados"] == "dados", "o caminho do JSON congelado deve ser relativo (P5)"
    assert congelado["canonico"]["ordem_media14"] == ["gpt", "l3b", "mix", "ds8", "l1b", "ds15"]


def test_meta_dados_e_relativo(recalculo, tmp_path):
    assert recalculo["meta"]["dados"] == "dados"
    assert CALC.rotulo_dados(RAIZ / "dados") == "dados"
    assert CALC.rotulo_dados(tmp_path / "rag_eval") == "rag_eval"      # fora do repositório: só o nome da pasta
    assert not os.path.isabs(CALC.rotulo_dados(tmp_path / "rag_eval"))


def test_tabelas_markdown_iguais_as_congeladas(congelado):
    gerado = IMPR.gerar(congelado)
    for nome, texto in gerado.items():
        assert texto == (RES / "tabelas" / nome).read_text(encoding="utf-8"), nome


def test_relevancia_sem_zeros_igual_a_saida_congelada(capsys):
    REL.main()
    obtido = capsys.readouterr().out.splitlines()
    esperado = (RES / "relevancia_sem_zeros.txt").read_text(encoding="utf-8").splitlines()
    if DADOS != RAIZ / "dados":
        obtido, esperado = obtido[1:], esperado[1:]   # a primeira linha traz o nome da pasta de dados
    assert obtido == esperado
    assert esperado[0].startswith("dados: dados |") and f"semente {CALC.SEED}" in esperado[0]   # a do bootstrap do Cap. 4


def test_recontagem_igual_a_congelada(capsys):
    """Recontagens da 3.5/4.1/Apêndice B (inclui configuração por lote, lida dos instantâneos de ``proveniencia/``)."""
    assert REC.MANIFESTO.is_file()
    REC.main(["--json"])
    obtido = json.loads(capsys.readouterr().out)
    esperado = json.loads((RES / "recontagem.json").read_text(encoding="utf-8"))
    assert obtido == esperado
    assert esperado["referencias_sem_resposta"]["n"] == 13
    assert esperado["contextos_cortados"]["total"] == 46
    assert esperado["contextos_cortados"]["heuristica_minuscula"] == 41
    assert esperado["tempo"]["barras_com_tempo"] == [] and esperado["tempo"]["colunas_de_tempo_no_csv"] == []
