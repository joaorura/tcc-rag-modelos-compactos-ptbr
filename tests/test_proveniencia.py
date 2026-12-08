"""Sempre roda: integridade dos arquivos copiados (SHA-256) e coerência do manifesto de proveniência."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_sha256sums_confere():
    linhas = [l for l in (RAIZ / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l]
    assert len(linhas) > 200
    for l in linhas:
        h, _, rel = l.partition("  ")
        assert _sha(RAIZ / rel) == h, rel


def test_sha256sums_cobre_todos_os_arquivos_de_dados():
    listados = {l.partition("  ")[2] for l in (RAIZ / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l}
    for base in ("dados", "proveniencia", "resultados", "corpus"):
        reais = {p.relative_to(RAIZ).as_posix() for p in (RAIZ / base).rglob("*") if p.is_file() and "__pycache__" not in p.parts
                 and "pdfs" not in p.relative_to(RAIZ / base).parts[:1]}
        assert reais <= listados, sorted(reais - listados)[:5]


def test_manifesto_copias_iguais_a_origem():
    m = json.loads((RAIZ / "proveniencia" / "manifesto.json").read_text(encoding="utf-8"))
    sem_patch = [a for a in m["arquivos"] if "patch" not in a]
    assert len(sem_patch) > 200
    for a in sem_patch:
        assert a["sha256_origem"] == a["sha256_destino"] == _sha(RAIZ / a["destino"]), a["destino"]
    for a in (a for a in m["arquivos"] if "patch" in a):
        assert a["sha256_destino"] == _sha(RAIZ / a["destino"]) and a["sha256_origem"] != a["sha256_destino"], a["destino"]
        assert (RAIZ / a["patch"]).is_file()


def test_manifesto_mapeia_cada_commit_citado_para_um_notebook():
    m = json.loads((RAIZ / "proveniencia" / "manifesto.json").read_text(encoding="utf-8"))
    citados = ["5cc9c97", "20dc40b", "0015237", "a91ed19", "901b490", "4253687", "609fa1e", "7c1b265", "f52bf7f",
               "90aa55b", "437046d", "021ff39", "5ead925", "dff3232", "0d47045", "7f22ef7"]
    assert len(m["evaluate_versoes"]) == 22
    for c in citados:
        assert (RAIZ / m["evaluate_por_commit"][c]).is_file(), c
        assert (RAIZ / m["commits"][c]["pasta"]).is_dir(), c
    assert len(m["parciais"]) == 24
    for p in m["parciais"]:
        assert _sha(RAIZ / p["arquivo"]) == p["sha256"]


def test_nenhum_arquivo_proibido_ou_chave():
    import re
    proibido = re.compile(r"(docker-compose|\.env$|/workflows/)")
    padroes = [re.compile(rb"\bsk-[A-Za-z0-9_-]{16,}"), re.compile(rb"OPENAI_API_KEY\s*[:=]\s*\S")]
    for p in RAIZ.rglob("*"):
        if ".git" in p.parts or not p.is_file() or p.relative_to(RAIZ).parts[0] == "tests":
            continue
        assert not proibido.search(p.as_posix()), p
        b = p.read_bytes()
        assert not any(q.search(b) for q in padroes), p
