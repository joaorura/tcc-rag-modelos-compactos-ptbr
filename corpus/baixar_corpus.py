#!/usr/bin/env python3
"""Baixa os 16 PDFs do corpus a partir de ``MANIFESTO.csv`` e confere o SHA-256 de cada um.

Os PDFs não são redistribuídos neste repositório (são catálogos e manuais do fabricante, e os termos de uso
do site vedam a republicação sem autorização). O manifesto registra, para cada arquivo usado no experimento,
o nome, o tamanho, o SHA-256 e a URL de origem. Este script reconstrói a pasta ``corpus/pdfs/``:

    python corpus/baixar_corpus.py                      # baixa o que falta e confere o hash
    python corpus/baixar_corpus.py --so-conferir        # confere sem guardar os arquivos
    python corpus/baixar_corpus.py --wayback            # usa a cópia do Internet Archive se a URL de origem falhar
    python corpus/baixar_corpus.py --json relatorio.json

Resultado por arquivo:

* ``OK``: o conteúdo da URL tem o mesmo SHA-256 do arquivo usado no experimento;
* ``DIVERGE``: a URL responde, mas o conteúdo mudou (o hash atual é mostrado); o arquivo NÃO é gravado como
  se fosse o original (com ``--manter-divergentes`` é gravado com o sufixo ``.divergente``);
* ``SEM URL``: o manifesto não tem URL viva para o arquivo;
* ``FALHA``: erro de rede ou resposta que não é PDF.

Só usa a biblioteca padrão e não chama nenhuma API paga. O código de saída é 0 se todos os arquivos estiverem
``OK`` e 1 caso contrário (``--permitir-faltas`` devolve 0 mesmo com ``SEM URL``, ``DIVERGE`` ou ``FALHA``).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

AQUI = Path(__file__).resolve().parent
UA = "Mozilla/5.0 (compatible; tcc-rag-modelos-compactos-ptbr corpus check)"


def ler_manifesto(caminho: Path) -> list[dict]:
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def baixar(url: str, tempo: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=tempo) as r:
        dados = r.read()
    if not dados.startswith(b"%PDF"):
        raise ValueError("a resposta não é um PDF")
    return dados


def conferir(linha: dict, usar_wayback: bool) -> tuple[str, bytes | None, str, str]:
    """Devolve (status, bytes, url_usada, detalhe)."""
    urls = [u for u in (linha.get("url_origem", ""),) if u]
    if usar_wayback and linha.get("url_wayback"):
        urls.append(linha["url_wayback"])
    if not urls:
        return "SEM URL", None, "", linha.get("observacao", "")
    ultimo = ""
    divergente = None
    for url in urls:
        try:
            dados = baixar(url)
        except (urllib.error.URLError, ValueError, OSError) as e:
            ultimo = f"{type(e).__name__}: {e}"
            continue
        h = hashlib.sha256(dados).hexdigest()
        if h == linha["sha256"]:
            return "OK", dados, url, ""
        divergente = ("DIVERGE", dados, url, f"hash atual {h} ({len(dados)} bytes); esperado {linha['sha256']} ({linha['bytes']} bytes)")
    if divergente:
        return divergente
    return "FALHA", None, urls[-1], ultimo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifesto", default=str(AQUI / "MANIFESTO.csv"))
    ap.add_argument("--destino", default=str(AQUI / "pdfs"), help="pasta de saída (padrão: corpus/pdfs)")
    ap.add_argument("--so-conferir", action="store_true", help="não grava os arquivos")
    ap.add_argument("--wayback", action="store_true", help="tenta a URL do Internet Archive se a de origem falhar")
    ap.add_argument("--manter-divergentes", action="store_true", help="grava com sufixo .divergente o que mudou")
    ap.add_argument("--permitir-faltas", action="store_true")
    ap.add_argument("--json", help="grava o relatório em JSON")
    a = ap.parse_args(argv)

    linhas = ler_manifesto(Path(a.manifesto))
    destino = Path(a.destino)
    if not a.so_conferir:
        destino.mkdir(parents=True, exist_ok=True)
    relatorio = []
    with tempfile.TemporaryDirectory():
        for ln in linhas:
            nome = ln["arquivo"]
            alvo = destino / nome
            if not a.so_conferir and alvo.is_file() and hashlib.sha256(alvo.read_bytes()).hexdigest() == ln["sha256"]:
                status, url, detalhe = "OK", "(já presente)", ""
            else:
                status, dados, url, detalhe = conferir(ln, a.wayback)
                if not a.so_conferir and dados is not None:
                    if status == "OK":
                        alvo.write_bytes(dados)
                    elif a.manter_divergentes:
                        alvo.with_name(nome + ".divergente").write_bytes(dados)
            relatorio.append({"arquivo": nome, "status": status, "url": url, "detalhe": detalhe})
            print(f"{status:8s} {nome}" + (f"  [{detalhe}]" if detalhe else ""))
    contagem = {s: sum(r["status"] == s for r in relatorio) for s in ("OK", "DIVERGE", "SEM URL", "FALHA")}
    print(f"\nresumo: {contagem}")
    if a.json:
        Path(a.json).write_text(json.dumps(relatorio, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if contagem["OK"] == len(relatorio):
        return 0
    return 0 if a.permitir_faltas else 1


if __name__ == "__main__":
    sys.exit(main())
