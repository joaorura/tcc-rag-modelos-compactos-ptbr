"""Subseção 3.5.1 do TCC: 57 das 58 páginas do corpus têm texto (a vazia é de ``especificacoes-tecnicas-sistema-equalizer.pdf``)."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DADOS = Path(os.environ.get("RAG_EVAL_DIR", RAIZ / "dados"))
_SPEC = importlib.util.spec_from_file_location("contar_paginas_indice", RAIZ / "scripts" / "contar_paginas_indice.py")
MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = MOD
_SPEC.loader.exec_module(MOD)


def test_57_das_58_paginas_tem_texto():
    r = MOD.contar(DADOS)
    assert (r["arquivos"], r["paginas"], r["paginas_com_texto"]) == (16, 58, 57)
    assert r["paginas_sem_texto"] == ["especificacoes-tecnicas-sistema-equalizer.pdf (página 1)"]


def test_igual_a_saida_congelada(capsys):
    MOD.main([])
    assert capsys.readouterr().out == (RAIZ / "resultados" / "paginas_indice.txt").read_text(encoding="utf-8")
