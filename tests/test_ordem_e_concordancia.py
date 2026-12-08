"""Dois números do Capítulo 3 e 4 que antes não tinham script: a ordem sem as amostras degeneradas (Seção 4.1.1)
e a coincidência por amostra entre duas rodadas (Seção 3.7.4).

Sem ``TCC_DIR`` rodam as comparações com as saídas congeladas e as afirmações numéricas; com ``TCC_DIR`` apontando
para os fontes ``.tex`` do TCC, o teste final confere o texto.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
DADOS = Path(os.environ.get("RAG_EVAL_DIR", RAIZ / "dados"))
RES = RAIZ / "resultados"
TCC = os.environ.get("TCC_DIR")


def _carregar(nome: str):
    sys.path.insert(0, str(RAIZ / "scripts"))
    spec = importlib.util.spec_from_file_location(nome, RAIZ / "scripts" / f"{nome}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nome] = mod
    spec.loader.exec_module(mod)
    return mod


ORDEM = _carregar("ordem_sem_degeneradas")
CONC = _carregar("concordancia_entre_rodadas")
COMPLETA = ["gpt", "l3b", "mix", "ds8", "l1b", "ds15"]


@pytest.fixture(scope="module")
def ordem():
    return ORDEM.calcular(DADOS)


@pytest.fixture(scope="module")
def conc():
    return CONC.calcular(DADOS)


def test_degeneradas_sao_27_e_56(ordem):
    assert ordem["n_degeneradas"] == {"soma_abaixo_de_60": 27, "criterio_amplo": 56}
    assert ordem["todas"]["amostras"] == 132 and ordem["sem_27"]["amostras"] == 105 and ordem["sem_56"]["amostras"] == 76


def test_ordem_completa_e_a_da_tabela_4_1(ordem):
    assert ordem["todas"]["ordem"] == COMPLETA
    assert ordem["todas"]["media14"] == {"gpt": 0.5315, "l3b": 0.4489, "mix": 0.4457, "ds8": 0.4375, "l1b": 0.4208, "ds15": 0.3464}


def test_sem_as_27_a_ordem_se_mantem(ordem):
    assert ordem["sem_27"]["ordem"] == COMPLETA and ordem["sem_27"]["mantem_ordem"] is True


def test_sem_as_56_so_mixtral_e_llama_3b_trocam(ordem):
    d = ordem["sem_56"]
    assert d["ordem"] == ["gpt", "mix", "l3b", "ds8", "l1b", "ds15"]
    assert d["trocam"] == ["l3b", "mix"] and d["mantem_ordem"] is False
    assert d["media14"]["mix"] == 0.4914 and d["media14"]["l3b"] == 0.4894


def test_ordem_igual_a_saida_congelada(capsys):
    ORDEM.main([])
    assert capsys.readouterr().out == (RES / "ordem_sem_degeneradas.txt").read_text(encoding="utf-8")


def test_131_amostras_com_trechos_iguais_e_medias_de_0_588_a_0_618(conc):
    assert conc["amostras_com_trechos_iguais"] == 131
    assert conc["media_min_max"] == [0.5878, 0.6183]
    assert len(conc["pares"]) == 10


def test_coincidencia_por_amostra_de_90_a_95_por_cento(conc):
    lo, hi = conc["fracao_min_max"]
    assert (round(lo, 3), round(hi, 3)) == (0.901, 0.947)
    assert (conc["pares"]["l3b-l1b"]["coincidem"], conc["pares"]["mix-ds8"]["coincidem"]) == (118, 124)
    assert round(100 * lo) == 90 and round(100 * hi) == 95


def test_concordancia_igual_a_saida_congelada(capsys):
    CONC.main([])
    assert capsys.readouterr().out == (RES / "concordancia_entre_rodadas.txt").read_text(encoding="utf-8")


@pytest.mark.skipif(not TCC, reason="TCC_DIR não definido: sem os fontes do TCC não há texto para conferir")
def test_texto_do_tcc_diz_o_que_o_recalculo_mostra():
    s41 = (Path(TCC) / "Cap04" / "Secao41_Resultados.tex").read_text(encoding="utf-8")
    s37 = (Path(TCC) / "Cap03" / "Secao37_Protocolo_de_Avaliação.tex").read_text(encoding="utf-8")
    assert "sem as 27 de contexto mais curto, ela se mantém" in s41
    assert "apenas o Mixtral~8x7B e o Llama~3.2~3B trocam de posição" in s41
    assert "nas 131 amostras em que as cinco rodadas de 2025 receberam os mesmos trechos" in s37
    assert "a precisão do contexto média variou de 0,588 a 0,618" in s37
    assert "o valor por amostra coincidiu em 90\\% a 95\\% das amostras" in s37
