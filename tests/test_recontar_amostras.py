"""Confere os números recontados por scripts/recontar_amostras.py contra o texto dos .tex.

Os testes são pulados quando os dados do experimento (RAG_EVAL_DIR ou o caminho padrão) não
existem, e o de idioma também quando o langdetect 1.0.9 não está instalado:
    uv run --with pytest --with langdetect==1.0.9 pytest tests/test_recontar_amostras.py -q
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("recontar_amostras", RAIZ / "scripts/recontar_amostras.py")
R = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = R
SPEC.loader.exec_module(R)

DADOS = R.dir_dados()
pytestmark = pytest.mark.skipif(not (DADOS / R.TESTSET).exists(), reason=f"dados ausentes em {DADOS}")


def _tex(padrao: str) -> str:
    tcc = Path(os.environ.get("TCC_DIR", RAIZ / "tcc"))
    if not tcc.is_dir():
        pytest.skip(f"fontes do TCC ausentes em {tcc} (defina TCC_DIR)")
    arqs = list(tcc.glob(padrao))
    assert len(arqs) == 1, padrao
    return re.sub(r"\s+", " ", arqs[0].read_text(encoding="utf-8"))


def _num(texto: str, padrao: str) -> int:
    m = re.search(padrao, texto)
    assert m, f"padrão não encontrado no .tex: {padrao}"
    return int(m.group(1))


@lru_cache(maxsize=None)
def _ts():
    return R.carregar_testset(DADOS)


def test_referencias_sem_resposta_conferem_com_secao35():
    s35 = _tex("Cap03/Secao35_*.tex")
    r = R.referencias_sem_resposta(_ts())
    assert r["n"] == _num(s35, r"Em (\d+) amostras, a resposta de referência apenas declara")
    # as expressões que o texto citava como exemplo (``não ...'') saíram da Seção 3.5 no corte de 04/12/2026


def test_contextos_cortados_conferem_com_secao35():
    s35 = _tex("Cap03/Secao35_*.tex")
    c = R.contextos_cortados(DADOS, _ts())
    assert c["total"] == _num(s35, r"Em (\d+) amostras, o primeiro contexto começa no meio de uma palavra")
    # a decomposição em minúscula/hífen/maiúscula e a contagem de contextos distintos saíram do texto (corte de 04/12/2026)
    assert c["heuristica_minuscula"] == _num(s35, r"começa com letra minúscula, são (\d+) amostras")
    assert c["total"] == c["minuscula"] + c["hifen"] + c["maiuscula"]


def test_concordancia_langdetect_confere_com_secao41():
    pytest.importorskip("langdetect")
    import langdetect

    assert getattr(langdetect, "__version__", "1.0.9") == "1.0.9"
    s41 = _tex("Cap04/Secao41_*.tex")
    res = R.idioma(DADOS)
    assert "langdetect}~1.0.9" in s41
    assert res["ds15"]["concordam"] == _num(s41, r"em (\d+) das 132 do DeepSeek-R1~1\.5B")
    assert sorted(x[1] for x in res["ds15"]["divergencias"]) == ["es", "mista"]
    assert [m for m, v in res.items() if v["concordam"] == v["n"] == 132] == ["gpt", "l3b", "mix", "ds8", "l1b"]
    pal = res["ds15"]["palavras"]
    # a distribuição do DeepSeek-R1 1.5B está na nota da Tabela 4.3 (a frase "distribuem-se, assim" saiu do texto)
    m = re.search(r"das (\d+) respostas finais que não estão em inglês, (\d+) estão em português, uma está em espanhol e uma mistura português e chinês", s41)
    assert m and (132 - pal["en"], pal["pt"], pal["es"], pal["mista"]) == (int(m.group(1)), int(m.group(2)), 1, 1)


@pytest.mark.skipif(not R.historico_disponivel(DADOS), reason="sem histórico git nem proveniencia/manifesto.json")
def test_tabela_de_execucao_confere_com_historico_git():
    s37 = _tex("Apendices/ApendiceB.tex")   # a tabela de execução foi para o Apêndice B (corte de 04/12/2026)
    cfg = R.configuracao(DADOS)
    lotes = {k: [x["linhas"] for x in v] for k, v in cfg["lotes"].items()}
    nb = cfg["notebook"]

    def linha(modelo):
        m = re.search(re.escape(modelo) + r" & ([^&]+) & ([^&]+) & ([^\\]+)\\\\", s37)
        assert m, modelo
        return [g.strip() for g in m.groups()]

    def tamanhos(celula):
        return [int(x) for x in re.findall(r"\d+", celula.split("(")[1].split(")")[0])]

    t, w, l = linha("GPT-4o-mini")
    assert t == nb["20dc40b"]["timeout"] == "2400" and nb["20dc40b"]["max_workers"] is None
    assert tamanhos(l) == lotes["gpt4omini"]
    t, w, l = linha("Llama 3.2 1B")
    assert (t, w) == (nb["609fa1e"]["timeout"], nb["609fa1e"]["max_workers"])
    assert tamanhos(l) == lotes["llama3.2_1b"][:5] and lotes["llama3.2_1b"][5] == 1 and "1 amostra à parte" in l
    t, w, l = linha("Mixtral 8x7B")
    assert (t, w) == (nb["90aa55b"]["timeout"], nb["90aa55b"]["max_workers"])
    assert tamanhos(l) == lotes["mixtral-8x7b-instruct"]
    t, w, l = linha("DeepSeek-R1 8B")
    assert t == nb["021ff39"]["timeout"] == nb["5ead925"]["timeout"]
    # lote 3 rodou com 1 worker (notebook em 021ff39 com index_csv=3); lotes 4 e 5 com 2 (5ead925)
    assert (nb["021ff39"]["index_csv"], nb["021ff39"]["max_workers"]) == ("3", "1")
    assert (nb["5ead925"]["index_csv"], nb["5ead925"]["max_workers"]) == ("5", "2")
    assert tamanhos(l) == lotes["deepseek-r1-8b"]
    t, w, l = linha("DeepSeek-R1 1.5B")
    assert (t, w) == (nb["0d47045"]["timeout"], nb["0d47045"]["max_workers"])
    assert tamanhos(l) == lotes["deepseek-r1-1.5b"]
    assert "Llama 3.2 3B & Não registrado & Não registrado & Não registrado" in s37


@pytest.mark.skipif(not R.historico_disponivel(DADOS), reason="sem histórico git nem proveniencia/manifesto.json")
def test_latencia_e_vram_nao_tem_registro():
    """O texto declara VRAM e latência como observadas, sem log: confere que não há log."""
    t = R.registros_de_tempo(DADOS)
    assert t["barras_com_tempo"] == [] and t["colunas_de_tempo_no_csv"] == []
    assert "não houve registro em \\textit{log}" in _tex("Cap04/Secao43_*.tex")
