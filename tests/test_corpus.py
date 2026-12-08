"""Sempre roda, sem rede: manifesto do corpus e lógica de conferência de ``corpus/baixar_corpus.py``."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baixar_corpus", RAIZ / "corpus" / "baixar_corpus.py")
BC = importlib.util.module_from_spec(_spec)
sys.modules["baixar_corpus"] = BC
_spec.loader.exec_module(BC)


def test_manifesto_tem_16_arquivos_e_58_paginas():
    linhas = BC.ler_manifesto(RAIZ / "corpus" / "MANIFESTO.csv")
    assert len(linhas) == 16
    assert sum(int(l["paginas"]) for l in linhas) == 58
    assert all(len(l["sha256"]) == 64 and int(l["bytes"]) > 0 for l in linhas)
    sem_url = sorted(l["arquivo"] for l in linhas if not l["url_origem"])
    assert sem_url == ["catalogo-perfection-sp.pdf", "composition-modular-jun-24.pdf"]
    assert all(l["url_origem"].startswith("https://www.cmcomandos.com.br/wp-content/uploads/") for l in linhas if l["url_origem"])


def test_conferir_marca_ok_diverge_sem_url_e_falha(monkeypatch):
    conteudo = b"%PDF-1.4 exemplo"
    linha = {"arquivo": "x.pdf", "bytes": str(len(conteudo)), "sha256": hashlib.sha256(conteudo).hexdigest(),
             "url_origem": "https://exemplo.invalid/x.pdf", "url_wayback": "https://exemplo.invalid/wb/x.pdf"}
    monkeypatch.setattr(BC, "baixar", lambda url, tempo=120: conteudo)
    assert BC.conferir(linha, False)[0] == "OK"
    monkeypatch.setattr(BC, "baixar", lambda url, tempo=120: b"%PDF-1.4 conteudo novo")
    status, dados, _, detalhe = BC.conferir(linha, False)
    assert status == "DIVERGE" and dados is not None and "hash atual" in detalhe

    def so_wayback(url, tempo=120):
        if "wb" not in url:
            raise OSError("fora do ar")
        return conteudo
    monkeypatch.setattr(BC, "baixar", so_wayback)
    assert BC.conferir(linha, False)[0] == "FALHA"
    assert BC.conferir(linha, True)[0] == "OK"
    assert BC.conferir({**linha, "url_origem": "", "url_wayback": ""}, False)[0] == "SEM URL"
