#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["langdetect==1.0.9"]
# ///
"""Recontagem, por script, dos números do TCC que antes eram digitados à mão.

Uso:
    uv run scripts/recontar_amostras.py [--dados DIR] [--json]

``--dados`` aponta para o repositório do experimento (``rag_eval``); o padrão é a variável de
ambiente ``RAG_EVAL_DIR`` ou ``<raiz do repositório>/dados``. Nada aqui chama API de LLM nem
rede: só lê ``testset_openai_4omini.jsonl``, ``persist/docstore.json``, os seis CSVs de resultado e
o histórico git do próprio ``rag_eval`` ou, no repositório público, os instantâneos de
``proveniencia/manifesto.json`` (``RECONTAR_HISTORICO=git`` força o git).

Critérios (cada número sai do critério, e não o contrário):

1. Referência sem resposta (Seção 3.5, "em N amostras ela apenas declara ..."). Candidatas: toda
   resposta de referência com uma declaração de ausência ou falta de clareza da informação
   (``PADRAO_AUSENCIA``: "não está/estão/é ... clara/definida/mencionada/detalhada/especificada",
   "não é clara", "não detalha/detalhe"). A expressão regular só levanta candidatas; o critério é
   semântico e foi aplicado pela leitura de cada uma (registrada em ``SUBSTANTIVAS``): conta a
   amostra cuja referência não afirma nenhum conteúdo específico que responda à pergunta. Ficam
   fora as que, antes da ressalva, dão resposta substantiva (linhas 14 e 15 do JSONL, 0-based, que
   citam eficiência, capacidade de carga, estabilidade). A linha 129 entra: "incluem diversas
   tecnologias avançadas" não nomeia nenhuma aplicação. O 12 anterior vinha de
   ``docs/audit/validacao-2026-10-22/final/numeros/testset.py``, cuja regex não casava
   "não detalha/detalhe" e por isso perdia a linha 129 (e, corretamente, a 14 e a 15).

2. Contexto cortado no meio de palavra (Seção 3.5, "46 = 38 + 4 + 4; 27 contextos distintos").
   Reconstrói-se o texto de cada página a partir de ``persist/docstore.json`` (texto pypdf que
   alimentou o ``HeadlineSplitter``) e localiza-se o primeiro contexto de referência de cada
   amostra pelos seus 40 primeiros caracteres. Contextos não localizados (resumos do
   ``AbstractQuerySynthesizer``) não contam. Em todas as ocorrências o caractere anterior no texto
   extraído precisa ser letra ou dígito, e então:
   - minúscula: o contexto começa com letra minúscula (continuação da palavra);
   - hífen: o contexto começa com ``-`` seguido de letra (``No|-break``);
   - maiúscula: o contexto começa com maiúscula e a junção de um sufixo do trecho anterior com o
     início do contexto ocorre no corpus como palavra de caixa coerente (toda minúscula, toda
     maiúscula ou só com inicial maiúscula) fora dos próprios pontos de corte
     (``ESPE|CIFICAÇÕES`` -> "ESPECIFICAÇÕES" em outras páginas). Isso separa o corte real das
     palavras que o pypdf colou (``LINEARES|CONCEPTION``, ``.com.br|ESTABILIZADOR``), que não são
     cortes e somam 6 amostras.
   O "N Ã O" com letras espaçadas fica fora: no texto extraído há espaço antes do contexto.
   A heurística sem fonte (primeiro contexto começa com minúscula) é contada à parte.

3. Idioma (Seção 4.1.2). Reimplementa o critério de palavras funcionais da Subseção 3.8 e o
   procedimento de ``docs/audit/validacao-2026-10-22/rodada4/numeros/analise.py``:
   ``langdetect`` 1.0.9 com ``DetectorFactory.seed = 0`` (fixado no original), comparando só as
   probabilidades de ``pt`` e ``en``; a classe "mista" do critério conta como divergência.

4. Configuração de execução (Tabela 3.x, ``tab:execucao``): lida do histórico git do
   ``rag_eval``. Tamanho de cada lote = linhas do CSV parcial na última versão gravada; *timeout*,
   ``max_workers`` e ``index_csv`` = estado do ``evaluate.ipynb`` em cada *commit*.

5. VRAM e latência: o script procura nos ``evaluate.ipynb`` do histórico barras de progresso com
   tempo decorrido; não há nenhuma (todas pararam em ``[00:00<?``), os CSVs não têm colunas de
   tempo e nenhum arquivo registra VRAM. Esses valores não são recalculáveis.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

PADRAO_DADOS = str(Path(__file__).resolve().parents[1] / "dados")
TESTSET = "testset_openai_4omini.jsonl"

MODELOS = {
    "gpt": "result_gpt4omini_gpt4omini.csv",
    "l3b": "result_gpt4omini_llama3.2_3b.csv",
    "mix": "result_gpt4omini_mixtral-8x7b-instruct.csv",
    "ds8": "result_gpt4omini_deepseek-r1-8b.csv",
    "l1b": "result_gpt4omini_llama3.2_1b.csv",
    "ds15": "result_gpt4omini_deepseek-r1-1.5b.csv",
}

csv.field_size_limit(10**9)


def dir_dados(arg: str | None = None) -> Path:
    return Path(arg or os.environ.get("RAG_EVAL_DIR") or PADRAO_DADOS)


def carregar_testset(dados: Path) -> list[dict]:
    with open(dados / TESTSET, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ------------------------------------------------------------------ 1. referência sem resposta
PADRAO_AUSENCIA = re.compile(
    r"n[aã]o (est[aá]|est[aã]o|[eé]) (claramente )?"
    r"(clar[oa]s?|definid[oa]s?|mencionad[oa]s?|detalhad[oa]s?|especificad[oa]s?)"
    r"|n[aã]o detalh(a|e|am)\b",
    re.I,
)
# Leitura registrada: candidatas cuja referência dá resposta substantiva antes da ressalva.
SUBSTANTIVAS = {
    14: "lista implicações (eficiência, capacidade de carga, estabilidade) antes de 'mas'",
    15: "afirma efeito sobre a eficiência energética antes de 'mas'",
}


def referencias_sem_resposta(ts: list[dict]) -> dict:
    candidatas = [i for i, t in enumerate(ts) if PADRAO_AUSENCIA.search(t["reference"])]
    contadas = [i for i in candidatas if i not in SUBSTANTIVAS]
    return {"candidatas": candidatas, "substantivas": sorted(SUBSTANTIVAS), "amostras": contadas,
            "n": len(contadas)}


# ------------------------------------------------------------------ 2. contexto cortado
PALAVRA = re.compile(r"[^\W_]+")


def paginas_docstore(dados: Path) -> dict:
    ds = json.loads((dados / "persist" / "docstore.json").read_text(encoding="utf-8"))
    por_pag = defaultdict(list)
    for v in ds["docstore/data"].values():
        d = v["__data__"]
        m = d["metadata"]
        por_pag[(m["file_name"], m["page_label"])].append((d["start_char_idx"], d["text"]))
    paginas = {}
    for chave, nos in por_pag.items():
        fim = max(s + len(t) for s, t in nos)
        buf = ["\x00"] * fim
        for s, t in sorted(nos):
            buf[s:s + len(t)] = list(t)
        paginas[chave] = "".join(buf)
    return paginas


def _caixa_coerente(w: str) -> bool:
    """Palavra toda minúscula, toda maiúscula ou só com a inicial maiúscula (não colada)."""
    return w.islower() or w.isupper() or (w[:1].isupper() and w[1:].islower())


def _tokens(paginas: dict) -> dict:
    """Ocorrências de cada palavra de caixa coerente: palavra minúscula -> [(página, início, fim)]."""
    occ = defaultdict(list)
    for k, p in paginas.items():
        for m in PALAVRA.finditer(p):
            if _caixa_coerente(m.group(0)):
                occ[m.group(0).lower()].append((k, m.start(), m.end()))
    return occ


def _classe_corte(c: str, paginas: dict, tokens: dict) -> str:
    alvo = c[:40]
    occ = [(k, m.start()) for k, p in paginas.items() for m in re.finditer(re.escape(alvo), p)]
    if not occ:
        return "nao_localizado"
    if not all(p > 0 and paginas[k][p - 1].isalnum() for k, p in occ):
        return "borda"
    if c[:1].islower():
        return "minuscula"
    if c[:1] == "-" and c[1:2].isalnum():
        return "hifen"
    if c[:1].isupper():
        inicio = PALAVRA.match(c).group(0)
        for k, p in occ:
            m = re.search(r"[^\W_]+$", paginas[k][:p])
            antes = m.group(0) if m else ""
            atestada = False
            for j in range(1, len(antes) + 1):
                # a junção precisa ocorrer no corpus fora dos próprios pontos de corte
                fora = [o for o in tokens.get((antes[-j:] + inicio).lower(), [])
                        if not any(o[0] == kk and o[1] < pp < o[2] for kk, pp in occ)]
                if fora:
                    atestada = True
                    break
            if not atestada:
                return "palavras_coladas"
        return "maiuscula"
    return "borda"


def contextos_cortados(dados: Path, ts: list[dict]) -> dict:
    paginas = paginas_docstore(dados)
    tokens = _tokens(paginas)
    classe = {c: _classe_corte(c, paginas, tokens) for c in {t["reference_contexts"][0] for t in ts}}
    por_amostra = Counter(classe[t["reference_contexts"][0]] for t in ts)
    cortes = ("minuscula", "hifen", "maiuscula")
    amostras = [i for i, t in enumerate(ts) if classe[t["reference_contexts"][0]] in cortes]
    heur = [i for i, t in enumerate(ts) if t["reference_contexts"][0][:1].islower()]
    return {
        "total": len(amostras),
        "minuscula": por_amostra["minuscula"],
        "hifen": por_amostra["hifen"],
        "maiuscula": por_amostra["maiuscula"],
        "contextos_distintos": sum(1 for v in classe.values() if v in cortes),
        "palavras_coladas_excluidas": por_amostra["palavras_coladas"],
        "nao_localizados": por_amostra["nao_localizado"],
        "amostras": amostras,
        "heuristica_minuscula": len(heur),
    }


# ------------------------------------------------------------------ 3. idioma
PT_FW = set("""de que não uma para com os das dos da pelo pela pelos pelas ao aos também mais
como seu sua seus suas ou se por foi está estão isso este esta estes estas essa esse
essas esses quando sobre entre até já muito muitos pode podem ser tem têm à às mas
porém o e em na nas é são deve devem sem possui possuem através onde qual quais""".split())
EN_FW = set("""the and of to is are in with that this it on by be an from which these
their they was were has have can also not such its at will would should if but what
how into than then there been being about other those may must provides""".split())
ES_FW = set("""el del y es lo los las en con una pero muy sin tengo hay su sus
usen tal vez""".split())
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]")


def texto_final(resp: str, modelo: str) -> str:
    if modelo in ("ds8", "ds15"):
        return resp.split("</think>")[-1] if "</think>" in resp else ""
    return resp


def idioma_palavras(texto: str) -> str:
    sem_espaco = re.sub(r"\s", "", texto)
    if sem_espaco and len(CJK.findall(sem_espaco)) / len(sem_espaco) >= 0.20:
        return "mista"
    toks = re.findall(r"[a-záéíóúâêôãõàçüñ]+", texto.lower())
    c = {"pt": sum(t in PT_FW for t in toks), "en": sum(t in EN_FW for t in toks),
         "es": sum(t in ES_FW for t in toks)}
    melhor = max(c, key=c.get)
    return "indet" if list(c.values()).count(c[melhor]) > 1 else melhor


def idioma_detector(texto: str) -> str:
    from langdetect import DetectorFactory, detect_langs

    DetectorFactory.seed = 0
    if not texto.strip():
        return "indet"
    try:
        probs = {l.lang: l.prob for l in detect_langs(texto)}
    except Exception:
        return "indet"
    pt, en = probs.get("pt", 0.0), probs.get("en", 0.0)
    if pt == en == 0.0:
        return "outro"
    return "pt" if pt >= en else "en"


def respostas(dados: Path, modelo: str) -> list[str]:
    with open(dados / MODELOS[modelo], encoding="utf-8") as f:
        return [r["response"] for r in csv.DictReader(f)]


def idioma(dados: Path, com_detector: bool = True) -> dict:
    out = {}
    for m in MODELOS:
        finais = [texto_final(r, m) for r in respostas(dados, m)]
        fw = [idioma_palavras(t) for t in finais]
        item = {"n": len(fw), "palavras": dict(Counter(fw))}
        if com_detector:
            det = [idioma_detector(t) for t in finais]
            item["concordam"] = sum(a == b for a, b in zip(fw, det))
            item["divergencias"] = [(i, a, b) for i, (a, b) in enumerate(zip(fw, det)) if a != b]
        out[m] = item
    return out


# ------------------------------------------------------------------ 4. configuração de execução
def _git(dados: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(dados), *args], capture_output=True, text=True,
                          check=True).stdout


def _linhas_csv(texto: str) -> int:
    return sum(1 for _ in csv.DictReader(io.StringIO(texto)))


# ------------------------------------------------------------------ histórico: git do rag_eval ou instantâneos
RAIZ_REPO = Path(__file__).resolve().parents[1]
MANIFESTO = RAIZ_REPO / "proveniencia" / "manifesto.json"
_MANIFESTO_CACHE: dict = {}


def manifesto() -> dict:
    if not _MANIFESTO_CACHE:
        _MANIFESTO_CACHE.update(json.loads(MANIFESTO.read_text(encoding="utf-8")))
    return _MANIFESTO_CACHE


def usar_instantaneos(dados: Path) -> bool:
    """Instantâneos de ``proveniencia/`` (``manifesto.json``) em vez de ``git show`` no rag_eval.

    Vale o manifesto quando ele existe; ``RECONTAR_HISTORICO=git`` força o histórico git do rag_eval (usado no
    teste diferencial) e ``RECONTAR_HISTORICO=instantaneos`` força os instantâneos."""
    modo = os.environ.get("RECONTAR_HISTORICO", "")
    if modo == "git":
        return False
    if modo == "instantaneos":
        return True
    return MANIFESTO.is_file()


def historico_disponivel(dados: Path) -> bool:
    return MANIFESTO.is_file() if usar_instantaneos(dados) else (dados / ".git").exists()


def _texto_notebook(dados: Path, commit: str) -> str:
    if usar_instantaneos(dados):
        return (RAIZ_REPO / manifesto()["evaluate_por_commit"][commit]).read_text(encoding="utf-8")
    return _git(dados, "show", f"{commit}:evaluate.ipynb")


def _parciais(dados: Path) -> list[tuple[str, str, str]]:
    """(nome, texto da última versão gravada, commit em que o arquivo foi adicionado), em ordem de nome."""
    if usar_instantaneos(dados):
        return [(p["nome"], (RAIZ_REPO / p["arquivo"]).read_text(encoding="utf-8"), p["commit_adicao"])
                for p in sorted(manifesto()["parciais"], key=lambda p: p["nome"])]
    nomes = sorted({l for l in _git(dados, "log", "--all", "--name-only", "--format=").splitlines()
                    if re.fullmatch(r"result_gpt4omini_.+_\d+\.csv", l)})
    saida = []
    for nome in nomes:
        ult = _git(dados, "log", "--all", "--diff-filter=AM", "-1", "--format=%h", "--", nome).strip()
        add = _git(dados, "log", "--all", "--diff-filter=A", "--format=%h", "--", nome).split()[-1]
        saida.append((nome, _git(dados, "show", f"{ult}:{nome}"), add))
    return saida


def _versoes_notebook(dados: Path) -> list[tuple[str, str | None]]:
    """Todas as versões de evaluate.ipynb (commit, texto), na ordem do ``git log``; texto ``None`` se não existir."""
    if usar_instantaneos(dados):
        return [(v["commit"], (RAIZ_REPO / v["arquivo"]).read_text(encoding="utf-8")) for v in manifesto()["evaluate_versoes"]]
    saida = []
    for c in _git(dados, "log", "--all", "--format=%h", "--", "evaluate.ipynb").split():
        try:
            saida.append((c, _git(dados, "show", f"{c}:evaluate.ipynb")))
        except subprocess.CalledProcessError:
            saida.append((c, None))
    return saida


def estado_notebook(dados: Path, commit: str) -> dict:
    nb = json.loads(_texto_notebook(dados, commit))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")

    def achar(p):
        m = re.search(p, src)
        return m.group(1) if m else None

    return {"timeout": achar(r"TIMEOUT\s*=\s*(\d+)"),
            "max_workers": achar(r"RunConfig\([^)]*max_workers\s*=\s*(\d+)"),
            "index_csv": achar(r"index_csv\s*=\s*(\d+)"),
            "fatia": achar(r"testset\[(\d*:\d*)\]")}


def configuracao(dados: Path) -> dict:
    """Lotes (CSVs parciais) e estado do notebook nos commits citados na nota da tabela."""
    lotes = defaultdict(list)
    for nome, texto_csv, add in _parciais(dados):
        base, idx = re.fullmatch(r"result_gpt4omini_(.+)_(\d+)\.csv", nome).groups()
        lotes[base].append({"lote": int(idx), "linhas": _linhas_csv(texto_csv),
                            "commit_adicao": add, "notebook_na_adicao": estado_notebook(dados, add)})
    for v in lotes.values():
        v.sort(key=lambda x: x["lote"])
    commits = ["20dc40b", "0015237", "a91ed19", "4253687", "609fa1e", "f52bf7f", "90aa55b",
               "021ff39", "5ead925", "0d47045", "7f22ef7"]
    return {"lotes": dict(lotes), "notebook": {c: estado_notebook(dados, c) for c in commits}}


# ------------------------------------------------------------------ 5. VRAM e latência
def registros_de_tempo(dados: Path) -> dict:
    """Procura barras tqdm com tempo decorrido em todas as versões de evaluate.ipynb."""
    versoes = _versoes_notebook(dados)
    barras = re.compile(r"(Running Query Engine|Evaluating):\s+\d+%\|[^|]*\|\s*\d+/\d+ \[(\d\d:\d\d(?::\d\d)?)<")
    achados = []
    for c, texto in versoes:
        if texto is None:
            continue
        achados += [(c, m.group(1), m.group(2)) for m in barras.finditer(texto) if m.group(2) != "00:00"]
    with open(dados / MODELOS["ds8"], encoding="utf-8") as f:
        colunas = next(csv.reader(f))
    return {"commits_examinados": len(versoes), "barras_com_tempo": achados,
            "colunas_de_tempo_no_csv": [c for c in colunas if re.search(r"time|lat|dur", c, re.I)]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", default=None)
    ap.add_argument("--json", action="store_true", help="imprime tudo em JSON")
    a = ap.parse_args(argv)
    dados = dir_dados(a.dados)
    ts = carregar_testset(dados)
    res = {"referencias_sem_resposta": referencias_sem_resposta(ts),
           "contextos_cortados": contextos_cortados(dados, ts),
           "idioma": idioma(dados)}
    if historico_disponivel(dados):
        res["configuracao"] = configuracao(dados)
        res["tempo"] = registros_de_tempo(dados)
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0
    r = res["referencias_sem_resposta"]
    print(f"1. referência sem resposta: {r['n']} (candidatas {len(r['candidatas'])}, "
          f"substantivas excluídas {r['substantivas']}): {r['amostras']}")
    c = res["contextos_cortados"]
    print(f"2. contexto cortado: {c['total']} = {c['minuscula']} minúscula + {c['hifen']} hífen + "
          f"{c['maiuscula']} maiúscula; {c['contextos_distintos']} contextos distintos; "
          f"palavras coladas excluídas {c['palavras_coladas_excluidas']}; "
          f"heurística minúscula {c['heuristica_minuscula']}")
    for m, v in res["idioma"].items():
        print(f"3. idioma {m}: {v['palavras']} | langdetect concorda {v['concordam']}/{v['n']} "
              f"{v['divergencias']}")
    if "configuracao" in res:
        for base, ls in res["configuracao"]["lotes"].items():
            print(f"4. lotes {base}: " + ", ".join(
                f"{x['lote']}:{x['linhas']} ({x['commit_adicao']} t={x['notebook_na_adicao']['timeout']} "
                f"w={x['notebook_na_adicao']['max_workers']})" for x in ls))
        for cm, st in res["configuracao"]["notebook"].items():
            print(f"4. notebook {cm}: {st}")
        t = res["tempo"]
        print(f"5. tempo: {t['commits_examinados']} versões do notebook; barras com tempo: "
              f"{t['barras_com_tempo'] or 'nenhuma'}; colunas de tempo no CSV: "
              f"{t['colunas_de_tempo_no_csv'] or 'nenhuma'}; VRAM: sem registro")
    return 0


if __name__ == "__main__":
    sys.exit(main())
