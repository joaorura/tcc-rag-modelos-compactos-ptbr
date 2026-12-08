"""Sempre roda: recontagem da Seção 3.5 (conjunto de testes) a partir de ``dados/``.

Os valores esperados são os que o TCC escreve na Seção 3.5. Com ``TCC_DIR`` definido, as frases do texto são
conferidas também.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
DADOS = Path(os.environ.get("RAG_EVAL_DIR", RAIZ / "dados"))
TCC = Path(os.environ.get("TCC_DIR", RAIZ / "tcc"))


def _mod(nome):
    spec = importlib.util.spec_from_file_location(nome, RAIZ / "scripts" / f"{nome}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[nome] = m
    spec.loader.exec_module(m)
    return m


C = _mod("contar_classificacao_testset")
T = _mod("trechos_vs_indice")


def test_csv_de_classificacao_confere_com_o_testset():
    ts, cl = C.carregar(DADOS)
    assert C.conferir_csv(ts, cl) == []


def test_contagens_da_secao_35():
    r = C.contar(DADOS)
    assert r["amostras"] == 132 and r["perguntas_distintas"] == 128 and r["perguntas_repetidas"] == 4
    assert r["tipos"] == {"específica": 64, "abstrata": 36, "comparativa": 32}
    assert len(r["sem_interrogacao"]) == 16
    assert len(r["grafia"]) == 30
    assert len(r["fora_do_dominio"]) == 5 and len(r["rodape"]) == 5
    assert r["contextos_todos_abaixo_de_60"] == 33 and r["contextos_soma_abaixo_de_60"] == 27
    assert r["primeiro_contexto_minuscula"] == 41 and r["degeneradas_criterio_amplo"] == 56
    assert r["comparativas"] == 32
    assert r["comparativas_grupos_de_contextos_identicos"] == [18, 14]
    assert r["comparativas_citam_relatorios_ou_fabricantes"] == 23


def test_listas_de_anotacao_iguais_ao_csv():
    r = C.contar(DADOS)
    ler = lambda f: [l for l in (DADOS / "anotacoes" / f).read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]  # noqa: E731
    assert [int(x) for x in ler("grafia_ids.txt")] == r["grafia"]
    fora = [tuple(l.split(";")) for l in ler("fora_do_tema_ids.txt")]
    assert sorted(int(i) for i, _ in fora) == sorted(r["fora_do_dominio"] + r["rodape"])
    assert sorted(c for _, c in fora) == ["fora-dominio"] * 5 + ["rodape"] * 5


def test_trechos_recuperados_x_indice_de_referencia():
    """Apêndice B: idênticos a todos os 48 distintos do GPT-4o-mini e a 45 dos 49 distintos nas demais rodadas."""
    r = T.contar(DADOS)
    assert r["nos_do_indice"] == 82
    assert (r["modelos"]["gpt"]["trechos_distintos"], r["modelos"]["gpt"]["identicos_a_nos_do_indice"]) == (48, 48)
    for k in ("l3b", "mix", "ds8", "l1b", "ds15"):
        assert (r["modelos"][k]["trechos_distintos"], r["modelos"][k]["identicos_a_nos_do_indice"]) == (49, 45), k


def test_figura_2_4_e_a_linha_76_do_conjunto():
    """README: a pergunta da Figura 2.4 é a linha 76 (base 0) do JSONL."""
    ts, _ = C.carregar(DADOS)
    assert ts[76]["user_input"] == "Qual é a função do Display de Cristal Líquido nas mensagens de alerta do No-Break?"


@pytest.mark.skipif(not (TCC / "Cap03").is_dir(), reason="fontes do TCC ausentes (defina TCC_DIR)")
def test_frases_da_secao_35_conferem_com_a_recontagem():
    texto = re.sub(r"\s+", " ", next((TCC / "Cap03").glob("Secao35_*.tex")).read_text(encoding="utf-8"))
    r = C.contar(DADOS)
    assert f"{len(r['sem_interrogacao'])} das 132 perguntas ficaram no formato de consulta" in texto
    assert f"{len(r['grafia'])} das 132 perguntas ficassem com palavras de letras trocadas" in texto
    assert f"{r['contextos_todos_abaixo_de_60']} têm todos os contextos de referência com menos de 60" in texto
    assert f"{r['degeneradas_criterio_amplo']} amostras degeneradas" in texto
    assert "18 geradas de um mesmo grupo de contextos" in texto and "14 de um mesmo par de contextos" in texto
    assert f"{r['comparativas_citam_relatorios_ou_fabricantes']} delas pedem a comparação" in texto
