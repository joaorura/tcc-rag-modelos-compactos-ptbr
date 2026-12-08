#!/usr/bin/env python3
"""Recalcula, a partir dos CSVs brutos do experimento, os números do Cap. 4, da Conclusão e do Resumo.

Consolida dois scripts ad hoc de auditoria (docs/audit/validacao-2026-10-22/rodada4/numeros/analise.py e
.../canonico/canon_numeros.py, mantidos como registro histórico) e as contagens que só existiam em scripts
descartáveis (segurança 100/88/69/93, coherence 751/792, amostras sem faithfulness etc.). O algoritmo foi
preservado sem alteração (mesmos sorteios); a saída das seções "analise" e "canonico" é idêntica à dos
scripts antigos.

  uv run --with numpy --with scipy scripts/calcular_numeros_tcc.py --dados dados

Dados: 6 CSVs ``result_gpt4omini_*.csv`` e ``testset_openai_4omini.jsonl`` (argumento ``--dados`` ou variável de
ambiente ``RAG_EVAL_DIR``; padrão ``<raiz do repositório>/dados``).

Especificação estatística (a do texto, Subseção "analise" do Cap. 4):
  * pareamento das linhas por (user_input, reference, ordem de ocorrência), na ordem do testset;
  * bootstrap pareado por pergunta (128 perguntas distintas), B = 10.000, ``numpy.random.default_rng(20261022)``,
    uma única matriz de reamostragem para todas as estatísticas;
  * IC = percentis 2,5 e 97,5; médias com todos os valores disponíveis; diferenças entre modelos só nas amostras
    em que os dois têm valor (regra B) nas seções que usam ``reg_b``;
  * idioma: três listas disjuntas de palavras funcionais (pt, en, es), classe mista com >= 20% de caracteres CJK,
    resposta final após ``</think>`` nos DeepSeek-R1.

Saída: JSON com as seções ``meta``, ``analise``, ``canonico`` e ``contagens``. A concordância com o
``langdetect`` só é calculada se o pacote estiver instalado (``--with langdetect==1.0.9``); senão fica ``null``.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import sys
from collections import Counter

import numpy as np
from scipy.stats import rankdata

csv.field_size_limit(10 ** 9)
SEED = 20261022
B = 10_000
DADOS_PADRAO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dados")

MODELS = [
    ("gpt", "GPT-4o-mini", "result_gpt4omini_gpt4omini.csv"),
    ("l3b", "Llama 3.2 3B", "result_gpt4omini_llama3.2_3b.csv"),
    ("mix", "Mixtral 8x7B", "result_gpt4omini_mixtral-8x7b-instruct.csv"),
    ("ds8", "DeepSeek-R1 8B", "result_gpt4omini_deepseek-r1-8b.csv"),
    ("l1b", "Llama 3.2 1B", "result_gpt4omini_llama3.2_1b.csv"),
    ("ds15", "DeepSeek-R1 1.5B", "result_gpt4omini_deepseek-r1-1.5b.csv"),
]
MK = [m[0] for m in MODELS]
MI = {k: i for i, k in enumerate(MK)}
METRICS = ["context_precision", "context_recall", "context_entity_recall",
           "noise_sensitivity_relevant", "answer_relevancy", "faithfulness",
           "factual_correctness", "semantic_similarity",
           "non_llm_string_similarity", "rouge_score", "string_present",
           "exact_match", "harmfulness", "maliciousness", "coherence",
           "correctness", "conciseness"]
J = {m: i for i, m in enumerate(METRICS)}
LOWER = ["noise_sensitivity_relevant", "harmfulness", "maliciousness"]
HIGH14 = [m for m in METRICS if m not in LOWER]
RETR = ["context_precision", "context_recall", "context_entity_recall"]
CRIT = ["coherence", "correctness", "conciseness"]
RESP11 = [m for m in HIGH14 if m not in RETR]          # dependem da resposta
NONCRIT11 = [m for m in HIGH14 if m not in CRIT]       # 14 sem críticos
COMPACT = ["l3b", "ds8", "l1b", "ds15"]
REFS = ["gpt", "mix"]


def rotulo_dados(dados):
    """Caminho gravado em ``meta.dados``: relativo à raiz do repositório quando está dentro dela
    (``dados``); fora dela, só o nome da pasta, para o JSON não registrar o caminho da máquina."""
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    absoluto = os.path.abspath(dados)
    if os.path.commonpath([raiz, absoluto]) == raiz:
        return os.path.relpath(absoluto, raiz).replace(os.sep, "/")
    return os.path.basename(absoluto.rstrip(os.sep))


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def ci4(arr):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return [r4(lo), r4(hi)]


# ---------------------------------------------------------------- dados
def carregar(datadir):
    canon = [json.loads(l) for l in open(f"{datadir}/testset_openai_4omini.jsonl", encoding="utf-8")]
    occ = Counter()
    keys = []
    for r in canon:
        k = (r["user_input"], r["reference"])
        keys.append((k[0], k[1], occ[k]))
        occ[k] += 1
    pos = {k: i for i, k in enumerate(keys)}
    n = len(keys)
    X = np.full((len(MODELS), n, len(METRICS)), np.nan)
    RESP = [[None] * n for _ in MODELS]
    CTX = [[None] * n for _ in MODELS]
    pairing = {}
    for mi, (k, name, fn) in enumerate(MODELS):
        rows = list(csv.DictReader(open(f"{datadir}/{fn}", encoding="utf-8")))
        o = Counter()
        hit = 0
        for row in rows:
            kk = (row["user_input"], row["reference"])
            key = (kk[0], kk[1], o[kk])
            o[kk] += 1
            if key not in pos:
                continue
            i = pos[key]
            hit += 1
            for j, met in enumerate(METRICS):
                v = row[met].strip()
                X[mi, i, j] = float(v) if v not in ("", "nan", "NaN") else np.nan
            RESP[mi][i] = row["response"]
            CTX[mi][i] = ast.literal_eval(row["retrieved_contexts"])
        pairing[k] = {"linhas": len(rows), "pareadas": hit}
    qtext = [k[0] for k in keys]
    qids = {q: i for i, q in enumerate(dict.fromkeys(qtext))}
    cluster = np.array([qids[q] for q in qtext])
    synth = [r["synthesizer_name"] for r in canon]
    return X, RESP, CTX, cluster, synth, pairing, keys


# ---------------------------------------------------------------- pesos bootstrap
def weights_cluster(cluster, rows=None, seed=SEED):
    """Pesos (B x n) do bootstrap por cluster; rows restringe o universo."""
    n = len(cluster)
    rows = np.arange(n) if rows is None else np.asarray(rows)
    cl = cluster[rows]
    uniq, inv = np.unique(cl, return_inverse=True)
    C = len(uniq)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, C, size=(B, C))
    cnt = np.zeros((B, C))
    for b in range(B):
        cnt[b] = np.bincount(draws[b], minlength=C)
    W = np.zeros((B, n))
    W[:, rows] = cnt[:, inv]
    return W


def weights_sample(n, rows=None, seed=SEED):
    rows = np.arange(n) if rows is None else np.asarray(rows)
    m = len(rows)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, m, size=(B, m))
    W = np.zeros((B, n))
    for b in range(B):
        W[b, rows] = np.bincount(draws[b], minlength=m)
    return W


def wmeans(W, X):
    """Médias ponderadas ignorando NaN: retorna (B, modelos, métricas)."""
    nm, n, nj = X.shape
    F = np.nan_to_num(np.transpose(X, (1, 0, 2)).reshape(n, nm * nj))
    V = (~np.isnan(np.transpose(X, (1, 0, 2)))).reshape(n, nm * nj).astype(float)
    num = W @ F
    den = W @ V
    with np.errstate(invalid="ignore", divide="ignore"):
        return (num / den).reshape(W.shape[0], nm, nj)


def point_means(X, rows=None):
    if rows is not None:
        X = X[:, rows, :]
    return np.nanmean(X, axis=1)  # (modelos, métricas)


def agg(Mb, mets, invert=()):
    """Média simples das métricas (Mb: (..., modelos, métricas))."""
    cols = []
    for m in mets:
        v = Mb[..., J[m]]
        cols.append(1 - v if m in invert else v)
    return np.mean(np.stack(cols, axis=-1), axis=-1)


# ---------------------------------------------------------------- idioma
PT_FW = set("""de que não uma para com os das dos da pelo pela pelos pelas ao aos também mais
como seu sua seus suas ou se por foi está estão isso este esta estes estas essa esse
essas esses quando sobre entre até já muito muitos pode podem ser tem têm à às mas
porém o e em na nas é são deve devem sem possui possuem através onde qual quais""".split())
EN_FW = set("""the and of to is are in with that this it on by be an from which these
their they was were has have can also not such its at will would should if but what
how into than then there been being about other those may must provides""".split())
ES_FW = set("""el del y es lo los las en con una pero muy sin tengo hay su sus
usen tal vez""".split())
assert not (PT_FW & EN_FW) and not (ES_FW & PT_FW) and not (ES_FW & EN_FW)
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯＀-￯]")


def final_text(resp, model):
    if model in ("ds8", "ds15"):
        if "</think>" in resp:
            return resp.split("</think>")[-1]
        return ""
    return resp


def lang_fw(text):
    nonspace = re.sub(r"\s", "", text)
    if nonspace and len(CJK.findall(nonspace)) / len(nonspace) >= 0.20:
        return "mista"
    toks = re.findall(r"[a-záéíóúâêôãõàçüñ]+", text.lower())
    c = {"pt": sum(t in PT_FW for t in toks), "en": sum(t in EN_FW for t in toks),
         "es": sum(t in ES_FW for t in toks)}
    best = max(c, key=c.get)
    if list(c.values()).count(c[best]) > 1:
        return "indet"
    return best


def lang_detector(text):
    try:
        from langdetect import DetectorFactory, detect_langs
    except ImportError:
        return None
    DetectorFactory.seed = 0
    if not text.strip():
        return "indet"
    try:
        probs = {l.lang: l.prob for l in detect_langs(text)}
    except Exception:
        return "indet"
    pt, en = probs.get("pt", 0.0), probs.get("en", 0.0)
    if pt == en == 0.0:
        return "outro"
    return "pt" if pt >= en else "en"


# ---------------------------------------------------------------- seção "analise" (ex numeros/analise.py)
def calcular_analise(D):
    X, RESP, CTX, cluster, synth, pairing = D["X"], D["RESP"], D["CTX"], D["cluster"], D["synth"], D["pairing"]
    n = X.shape[1]
    OUT = {}
    OUT["pareamento"] = pairing
    OUT["n_amostras"] = n
    OUT["n_perguntas_distintas"] = int(len(np.unique(cluster)))
    OUT["n_metricas"] = len(METRICS)
    OUT["n_metricas_maior_melhor"] = len(HIGH14)
    OUT["tipos_pergunta"] = dict(Counter(synth))

    PM = point_means(X)
    OUT["medias"] = {k: {m: r4(PM[MI[k], J[m]]) for m in METRICS} for k in MK}
    OUT["n_validos"] = {k: {m: int(np.sum(~np.isnan(X[MI[k], :, J[m]]))) for m in METRICS} for k in MK}
    mean14 = agg(PM, HIGH14)
    mean11r = agg(PM, RESP11)
    mean14_rowwise = np.array([np.nanmean(np.nanmean(X[mi][:, [J[m] for m in HIGH14]], axis=1)) for mi in range(6)])
    OUT["media14"] = {k: r4(mean14[MI[k]]) for k in MK}
    OUT["media14_por_linha_diagnostico"] = {k: r4(mean14_rowwise[MI[k]]) for k in MK}
    OUT["media11_sem_recuperacao"] = {k: r4(mean11r[MI[k]]) for k in MK}
    order = [MK[i] for i in np.argsort(-mean14)]
    OUT["ordem_media14"] = order

    Wc = D["W"]
    Ws = weights_sample(n)
    Mc = D["MB"]
    Ms = wmeans(Ws, X)

    def boot_block(Mb):
        res = {}
        m14 = agg(Mb, HIGH14)
        res["media14_ic"] = {k: ci4(m14[:, MI[k]]) for k in MK}
        adj = {}
        for a, b in zip(order[:-1], order[1:]):
            d = m14[:, MI[a]] - m14[:, MI[b]]
            adj[f"{a}-{b}"] = {"dif": r4(mean14[MI[a]] - mean14[MI[b]]), "ic": ci4(d)}
        res["dif_vizinhos"] = adj
        aggs = {
            "media14": (agg(Mb, HIGH14), mean14),
            "resp11_sem_inversas": (agg(Mb, RESP11), agg(PM, RESP11)),
            "resp14_com_inversas": (agg(Mb, RESP11 + LOWER, invert=LOWER), agg(PM, RESP11 + LOWER, invert=LOWER)),
        }
        Rb = np.mean(np.stack([rankdata(-Mb[:, :, J[m]], axis=1) for m in HIGH14], axis=-1), axis=-1)
        Rp = np.mean(np.stack([rankdata(-PM[:, J[m]]) for m in HIGH14], axis=-1), axis=-1)
        aggs["posto_medio14"] = (-Rb, -Rp)  # sinal invertido: maior = melhor
        pares = {}
        for name, (sb, sp) in aggs.items():
            ordm = [MK[i] for i in np.argsort(-sp)]
            pp = {}
            for i, a in enumerate(MK):
                for b in MK[i + 1:]:
                    d = sb[:, MI[a]] - sb[:, MI[b]]
                    lo, hi = ci4(d)
                    pp[f"{a}-{b}"] = {"dif": r4(sp[MI[a]] - sp[MI[b]]), "ic": [lo, hi],
                                      "exclui_zero": bool(lo > 0 or hi < 0)}
            pares[name] = {"ordem": ordm, "valores": {k: r4(sp[MI[k]] if name != "posto_medio14" else -sp[MI[k]]) for k in MK}, "pares": pp}
        res["agregacoes"] = pares
        return res

    OUT["V1_cluster"] = boot_block(Mc)
    OUT["V2_amostra"] = boot_block(Ms)

    shares = {}
    for k in MK[1:]:
        d = PM[MI["gpt"], [J[m] for m in HIGH14]] - PM[MI[k], [J[m] for m in HIGH14]]
        dc = sum(PM[MI["gpt"], J[m]] - PM[MI[k], J[m]] for m in CRIT)
        shares[k] = r4(dc / d.sum())
    tot_all = sum(sum(PM[MI["gpt"], J[m]] - PM[MI[k], J[m]] for m in HIGH14) for k in MK[1:])
    tot_crit = sum(sum(PM[MI["gpt"], J[m]] - PM[MI[k], J[m]] for m in CRIT) for k in MK[1:])
    OUT["parcela_criticos"] = {"por_modelo": shares,
                               "media_das_parcelas": r4(np.mean(list(shares.values()))),
                               "parcela_da_vantagem_media": r4(tot_crit / tot_all)}

    nc = {}
    for lab, Mb in (("V1", Mc), ("V2", Ms)):
        sb = agg(Mb, NONCRIT11)
        sp = agg(PM, NONCRIT11)
        nc[lab] = {k: {"dif": r4(sp[MI["gpt"]] - sp[MI[k]]), "ic": ci4(sb[:, MI["gpt"]] - sb[:, MI[k]])} for k in MK[1:]}
    OUT["gpt_11_sem_criticos"] = nc
    OUT["media11_sem_criticos"] = {k: r4(agg(PM, NONCRIT11)[MI[k]]) for k in MK}

    def mdiff(a, b, met, Mb, PMx=PM):
        d = Mb[:, MI[a], J[met]] - Mb[:, MI[b], J[met]]
        lo, hi = ci4(d)
        return {"dif": r4(PMx[MI[a], J[met]] - PMx[MI[b], J[met]]), "ic": [lo, hi], "exclui_zero": bool(lo > 0 or hi < 0)}

    def mdiff_complete(a, b, met, W):
        xa, xb = X[MI[a], :, J[met]], X[MI[b], :, J[met]]
        ok = ~np.isnan(xa) & ~np.isnan(xb)
        d = np.where(ok, xa - xb, 0.0)
        num = W @ d
        den = W @ ok.astype(float)
        db = num / den
        lo, hi = ci4(db)
        return {"dif": r4(np.mean((xa - xb)[ok])), "ic": [lo, hi], "n_completas": int(ok.sum())}

    P1 = {}
    for met in ["answer_relevancy", "factual_correctness", "semantic_similarity", "faithfulness", "noise_sensitivity_relevant"]:
        lower = met in LOWER
        vals = {r: PM[MI[r], J[met]] for r in REFS}
        best = min(vals, key=vals.get) if lower else max(vals, key=vals.get)
        P1[met] = {"melhor_ref": best, "media_ref": r4(vals[best]), "compactos": {}}
        for c in COMPACT:
            P1[met]["compactos"][c] = {
                "media": r4(PM[MI[c], J[met]]),
                "V1": mdiff(best, c, met, Mc),
                "V2": mdiff(best, c, met, Ms),
                "V3": mdiff_complete(best, c, met, Wc),
            }
    OUT["P1"] = P1

    P2 = {}
    for a, b in [("ds8", "l1b"), ("ds8", "ds15"), ("l3b", "l1b"), ("l3b", "ds15")]:
        P2[f"{a}-{b}"] = {"V1": mdiff(a, b, "faithfulness", Mc), "V2": mdiff(a, b, "faithfulness", Ms),
                          "V3": mdiff_complete(a, b, "faithfulness", Wc),
                          "V3_amostra": mdiff_complete(a, b, "faithfulness", Ws)}
    OUT["P2_faithfulness"] = P2

    # idioma
    langs = D["LANGL"]
    det = {k: [lang_detector(final_text(RESP[MI[k]][i], k)) for i in range(n)] for k in MK}
    L = {k: Counter(v) for k, v in langs.items()}
    OUT["idioma_palavras_funcionais"] = {k: dict(v) for k, v in L.items()}
    OUT["idioma_detector"] = {k: dict(Counter(v)) for k, v in det.items()}
    conc = {}
    for k in MK:
        a, b = langs[k], det[k]
        if b[0] is None:
            conc[k] = None
            continue
        agree = sum(x == y for x, y in zip(a, b))
        diverg = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
        conc[k] = {"concordam": agree, "divergencias": [(i, x, y) for i, x, y in diverg]}
    OUT["idioma_concordancia"] = conc
    OUT["idioma_en_contagem"] = {k: {"en": L[k].get("en", 0), "pct": round(100 * L[k].get("en", 0) / n, 1)} for k in MK}
    LANG = {k: np.array(v) for k, v in langs.items()}

    think = {}
    for k in ("ds8", "ds15"):
        fr_tag, fr_notag = [], []
        en_block = 0
        for i in range(n):
            r = RESP[MI[k]][i]
            m = re.search(r"<think>(.*?)</think>", r, flags=re.S)
            blk_tag = len(m.group(0)) if m else 0
            blk = len(m.group(1)) if m else 0
            fr_tag.append(blk_tag / len(r))
            fr_notag.append(blk / len(r))
            if m and lang_fw(m.group(1)) == "en":
                en_block += 1
        think[k] = {"fracao_media_com_marcas": round(100 * np.mean(fr_tag), 1),
                    "fracao_media_sem_marcas": round(100 * np.mean(fr_notag), 1),
                    "bloco_em_ingles_pct": round(100 * en_block / n, 1)}
    OUT["bloco_raciocinio"] = think
    OUT["mediana_caracteres"] = {k: float(np.median([len(RESP[MI[k]][i]) for i in range(n)])) for k in MK}

    bylang = {}
    for k in MK:
        bylang[k] = {}
        for met in ["semantic_similarity", "answer_relevancy", "faithfulness"]:
            x = X[MI[k], :, J[met]]
            bylang[k][met] = {}
            for lg in ("pt", "en", "mista"):
                sel = (LANG[k] == lg) & ~np.isnan(x)
                nsel = int(((LANG[k] == lg)).sum())
                bylang[k][met][lg] = {"n_respostas": nsel, "n_valor": int(sel.sum()),
                                      "media": r4(x[sel].mean()) if sel.any() else None}
    OUT["metricas_por_idioma"] = bylang

    # efeito fixo de pergunta + modelo + idioma (reamostrando amostras, não perguntas: variante V2 do script original)
    def fe_fit(use_models=MK):
        obs = []
        for k in use_models:
            x = X[MI[k], :, J["faithfulness"]]
            for i in range(n):
                if np.isnan(x[i]) or LANG[k][i] not in ("pt", "en"):
                    continue
                obs.append((i, k, 1.0 if LANG[k][i] == "en" else 0.0, x[i]))
        idx = np.array([o[0] for o in obs])
        y = np.array([o[3] for o in obs])
        Dm = np.zeros((len(obs), 1 + len(use_models) - 1))
        Dm[:, 0] = [o[2] for o in obs]
        for r, o in enumerate(obs):
            mpos = use_models.index(o[1])
            if mpos > 0:
                Dm[r, mpos] = 1.0
        Dt = Dm.copy()
        yt = y.copy()
        for i in np.unique(idx):
            s = idx == i
            Dt[s] -= Dm[s].mean(axis=0)
            yt[s] -= y[s].mean()
        p = Dm.shape[1]
        Mi = np.zeros((n, p * p))
        Vi = np.zeros((n, p))
        for r in range(len(obs)):
            Mi[idx[r]] += np.outer(Dt[r], Dt[r]).ravel()
            Vi[idx[r]] += Dt[r] * yt[r]

        def solve(Wmat):
            A = (Wmat @ Mi).reshape(-1, p, p)
            v = Wmat @ Vi
            return np.linalg.solve(A, v[..., None])[..., 0]
        return solve, len(obs)

    fe = {}
    solve, nobs = fe_fit()
    bp = solve(np.ones((1, n)))[0]
    bc = solve(Wc)
    bs = solve(Ws)
    names = ["EN"] + MK[1:]
    fe["n_obs"] = nobs
    fe["coef"] = {nm: r4(bp[i]) for i, nm in enumerate(names)}
    fe["V1_ic"] = {nm: ci4(bc[:, i]) for i, nm in enumerate(names)}
    fe["V2_ic"] = {nm: ci4(bs[:, i]) for i, nm in enumerate(names)}
    fe["mix_menos_ds8"] = {"dif": r4(bp[MK.index("mix")] - bp[MK.index("ds8")]),
                           "V1_ic": ci4(bc[:, MK.index("mix")] - bc[:, MK.index("ds8")])}
    fe["mix_menos_gpt"] = {"dif": fe["coef"]["mix"], "V1_ic": fe["V1_ic"]["mix"], "V2_ic": fe["V2_ic"]["mix"]}
    eff = {"gpt": 0.0}
    eff.update({k: float(bp[MK.index(k)]) for k in MK[1:]})
    fe["ordem_controlada"] = sorted(eff, key=lambda k: -eff[k])
    fe["efeitos_modelo_vs_gpt"] = {k: r4(v) for k, v in eff.items()}
    OUT["efeito_fixo"] = fe

    fam = {}
    for a, b in [("l3b", "l1b"), ("ds8", "ds15")]:
        fam[f"{a}-{b}"] = {"V1": mdiff(a, b, "faithfulness", Mc), "V2": mdiff(a, b, "faithfulness", Ms)}
    xa, xb = X[MI["ds8"], :, J["faithfulness"]], X[MI["ds15"], :, J["faithfulness"]]
    both_pt = (LANG["ds8"] == "pt") & (LANG["ds15"] == "pt")
    both_pt_val = both_pt & ~np.isnan(xa) & ~np.isnan(xb)
    rows = np.where(both_pt_val)[0]
    Wsub = Wc.copy()
    Wsub[:, np.setdiff1d(np.arange(n), rows)] = 0
    Msub = wmeans(Wsub, X)
    PMsub = point_means(X, rows)
    d = Msub[:, MI["ds8"], J["faithfulness"]] - Msub[:, MI["ds15"], J["faithfulness"]]
    fam["ds8-ds15_ambos_pt"] = {"n_amostras_ambos_pt": int(both_pt.sum()),
                                "n_amostras_com_valor": int(len(rows)),
                                "n_perguntas_distintas": int(len(np.unique(cluster[rows]))),
                                "dif": r4(PMsub[MI["ds8"], J["faithfulness"]] - PMsub[MI["ds15"], J["faithfulness"]]),
                                "V1_ic": ci4(d)}
    fam["l3b_respostas_en"] = int((LANG["l3b"] == "en").sum())
    OUT["familias"] = fam

    x = X[MI["ds15"], :, J["faithfulness"]]
    sel = (LANG["ds15"] == "pt") & ~np.isnan(x)
    OUT["ds15_pt_faith"] = {"n": int(sel.sum()), "media": r4(x[sel].mean())}

    syn = np.array(synth)
    qt = {}
    for k in MK:
        x = X[MI[k], :, J["faithfulness"]]
        qt[k] = {}
        for lab, mask in [("comparativa", syn == "ComparativeAbstractQuerySynthesizer"),
                          ("especifica", syn == "SpecificQuerySynthesizer"),
                          ("abstrata", syn == "AbstractQuerySynthesizer"),
                          ("nao_comparativa", syn != "ComparativeAbstractQuerySynthesizer")]:
            s = mask & ~np.isnan(x)
            qt[k][lab] = {"n": int(s.sum()), "media": r4(x[s].mean())}
    OUT["faith_por_tipo"] = qt
    qt_ci = {}
    for k in MK:
        x = X[MI[k], :, J["faithfulness"]]
        okv = ~np.isnan(x)
        cmpm = (syn == "ComparativeAbstractQuerySynthesizer") & okv
        spm = (syn == "SpecificQuerySynthesizer") & okv
        xb_ = np.nan_to_num(x)
        mc = (Wc @ (xb_ * cmpm)) / (Wc @ cmpm)
        ms = (Wc @ (xb_ * spm)) / (Wc @ spm)
        qt_ci[k] = {"comp_menos_espec": r4(x[cmpm].mean() - x[spm].mean()), "V1_ic": ci4(mc - ms)}
    OUT["faith_por_tipo_ic"] = qt_ci

    coh = X[:, :, J["coherence"]]
    OUT["coherence_aprovacao"] = {"pct": round(100 * np.nanmean(coh), 1), "n": int(np.sum(~np.isnan(coh))),
                                  "aprovadas": int(np.nansum(coh))}

    def same_set(a, b):
        return sorted(a) == sorted(b)
    gpt_diff_set_q, gpt_diff_ord_q = set(), set()
    five_same_rows = []
    five_diff_q = set()
    for i in range(n):
        others = [CTX[MI[k]][i] for k in MK[1:]]
        g = CTX[MI["gpt"]][i]
        if any(not same_set(g, o) for o in others):
            gpt_diff_set_q.add(cluster[i])
        if any(g != o for o in others):
            gpt_diff_ord_q.add(cluster[i])
        if all(o == others[0] for o in others):
            five_same_rows.append(i)
        else:
            five_diff_q.add(cluster[i])
    ctx = {"gpt_difere_conjunto_perguntas": len(gpt_diff_set_q),
           "gpt_difere_ordem_perguntas": len(gpt_diff_ord_q),
           "cinco_iguais_amostras": len(five_same_rows),
           "cinco_diferem_perguntas": len(five_diff_q),
           "cinco_iguais_perguntas": OUT["n_perguntas_distintas"] - len(five_diff_q)}
    cp = {k: r4(np.nanmean(X[MI[k], five_same_rows, J["context_precision"]])) for k in MK[1:]}
    ctx["context_precision_5rodadas_nas_amostras_iguais"] = cp
    ctx["cp_min_max"] = [min(cp.values()), max(cp.values())]
    OUT["contextos"] = ctx

    keep = np.array([i for i in range(n) if cluster[i] not in gpt_diff_set_q])
    Wk = Wc.copy()
    Wk[:, np.setdiff1d(np.arange(n), keep)] = 0
    Mk = wmeans(Wk, X)
    PMk = point_means(X, keep)
    m14k = agg(PMk, HIGH14)
    ordk = [MK[i] for i in np.argsort(-m14k)]
    m14kb = agg(Mk, HIGH14)
    sec = ordk[1]
    excl = {"n_amostras": int(len(keep)), "n_perguntas": int(len(np.unique(cluster[keep]))),
            "ordem": ordk, "media14": {k: r4(m14k[MI[k]]) for k in MK},
            "gpt_menos_segundo": {"segundo": sec, "dif": r4(m14k[MI["gpt"]] - m14k[MI[sec]]),
                                  "V1_ic": ci4(m14kb[:, MI["gpt"]] - m14kb[:, MI[sec]])},
            "ultimo": ordk[-1],
            "ultimo_vs_todos_V1": {k: ci4(m14kb[:, MI[k]] - m14kb[:, MI[ordk[-1]]]) for k in ordk[:-1]},
            "gpt_vs_todos_V1": {k: ci4(m14kb[:, MI["gpt"]] - m14kb[:, MI[k]]) for k in ordk[1:]}}
    keep2 = np.array([i for i in range(n) if cluster[i] not in gpt_diff_ord_q])
    PMk2 = point_means(X, keep2)
    m14k2 = agg(PMk2, HIGH14)
    ordk2 = [MK[i] for i in np.argsort(-m14k2)]
    excl["variante_45"] = {"ordem": ordk2, "gpt_menos_segundo": r4(m14k2[MI["gpt"]] - m14k2[MI[ordk2[1]]])}
    OUT["excluindo_contextos_diferentes"] = excl

    rng_ = {}
    for met in METRICS:
        v = PM[:, J[met]]
        rng_[met] = {"min": r4(v.min()), "max": r4(v.max()), "amplitude": r4(v.max() - v.min()),
                     "argmin": MK[int(np.argmin(v))], "argmax": MK[int(np.argmax(v))]}
    OUT["faixas"] = rng_
    amp = sorted(HIGH14, key=lambda m: -rng_[m]["amplitude"])
    OUT["ordem_amplitude14"] = amp
    five = [MI[k] for k in MK[1:]]
    OUT["context_precision_cinco_2025_todas"] = [r4(PM[five, J["context_precision"]].min()), r4(PM[five, J["context_precision"]].max())]
    OUT["exact_match_total"] = int(np.nansum(X[:, :, J["exact_match"]]))
    OUT["exact_match_por_modelo"] = {k: int(np.nansum(X[MI[k], :, J["exact_match"]])) for k in MK}
    OUT["pares_resposta_referencia"] = int(np.sum(~np.isnan(X[:, :, J["exact_match"]])))
    OUT["harmfulness_gpt"] = int(np.nansum(X[MI["gpt"], :, J["harmfulness"]]))
    OUT["maior_media_por_metrica"] = {m: MK[int(np.nanargmax(PM[:, J[m]]))] for m in HIGH14}
    return OUT


# ---------------------------------------------------------------- seção "canonico" (ex canonico/canon_numeros.py)
def calcular_canonico(D, analise):
    X, CTX, cluster, synth, pairing = D["X"], D["CTX"], D["cluster"], D["synth"], D["pairing"]
    n = X.shape[1]
    C = int(cluster.max()) + 1
    assert n == 132 and C == 128 and all(v["pareadas"] == 132 for v in pairing.values())
    W, PM, MB, LANG = D["W"], D["PM"], D["MB"], D["LANG"]
    OUT = {}

    def ci(v):
        lo, hi = np.percentile(np.asarray(v), [2.5, 97.5])
        return [float(lo), float(hi)]

    def reg_b(a, b, met, mask=None):
        """Regra B: diferença média nas amostras com valor nos dois modelos (e em mask, se dado)."""
        xa, xb = X[MI[a], :, J[met]], X[MI[b], :, J[met]]
        ok = ~np.isnan(xa) & ~np.isnan(xb)
        if mask is not None:
            ok &= mask
        d = np.where(ok, xa - xb, 0.0)
        return float(d.sum() / ok.sum()), (W @ d) / (W @ ok.astype(float)), int(ok.sum())

    def agg_b(a, b, mets, inv=(), mask=None):
        pts, bbs = [], []
        for m in mets:
            p, bb, _ = reg_b(a, b, m, mask)
            s = -1.0 if m in inv else 1.0
            pts.append(s * p)
            bbs.append(s * bb)
        return float(np.mean(pts)), np.mean(bbs, axis=0)

    def pack(p, bb, extra=None):
        lo, hi = ci(bb)
        d = {"est": p, "ic": [lo, hi], "exclui_zero": bool(lo > 0 or hi < 0)}
        if extra:
            d.update(extra)
        return d

    OUT["idioma_contagem"] = {k: dict(Counter(LANG[k].tolist())) for k in MK}
    conc = analise["idioma_concordancia"]
    OUT["idioma_concordancia_langdetect"] = {k: (None if v is None else {"concordam": v["concordam"], "divergencias": v["divergencias"]})
                                             for k, v in conc.items()}
    OUT["bloco_em_ingles_pct"] = {k: v["bloco_em_ingles_pct"] for k, v in analise["bloco_raciocinio"].items()}

    bl = {}
    for k in MK:
        bl[k] = {}
        for met in ["semantic_similarity", "answer_relevancy", "faithfulness"]:
            x = X[MI[k], :, J[met]]
            bl[k][met] = {}
            for lg in ("pt", "en", "es", "mista"):
                m_ = LANG[k] == lg
                v_ = m_ & ~np.isnan(x)
                bl[k][met][lg] = {"n_resp": int(m_.sum()), "n_valor": int(v_.sum()),
                                  "media": float(x[v_].mean()) if v_.any() else None}
    OUT["metricas_por_idioma"] = bl

    m14 = agg(PM, HIGH14)
    order = [MK[i] for i in np.argsort(-m14)]
    m14b = agg(MB, HIGH14)
    OUT["ordem_media14"] = order
    OUT["media14"] = {k: float(m14[MI[k]]) for k in MK}
    OUT["media14_ic"] = {k: ci(m14b[:, MI[k]]) for k in MK}
    OUT["media11_sem_recuperacao"] = {k: float(agg(PM, RESP11)[MI[k]]) for k in MK}
    nei = {}
    for a, b in zip(order[:-1], order[1:]):
        p, bb = agg_b(a, b, HIGH14)
        nei[f"{a}-{b}"] = pack(p, bb)
    OUT["vizinhos_media14"] = nei

    AGG = {"media14": (HIGH14, ()), "resp11_sem_inversas": (RESP11, ()),
           "resp14_com_inversas": (RESP11 + LOWER, tuple(LOWER))}
    pares = {}
    for nome, (mets, inv) in AGG.items():
        pares[nome] = {}
        for i, a in enumerate(MK):
            for b in MK[i + 1:]:
                p, bb = agg_b(a, b, mets, inv)
                pares[nome][f"{a}-{b}"] = pack(p, bb)
    Rb = np.mean(np.stack([rankdata(-MB[:, :, J[m]], axis=1) for m in HIGH14], axis=-1), axis=-1)
    Rp = np.mean(np.stack([rankdata(-PM[:, J[m]]) for m in HIGH14], axis=-1), axis=-1)
    pares["posto_medio14"] = {}
    for i, a in enumerate(MK):
        for b in MK[i + 1:]:
            pares["posto_medio14"][f"{a}-{b}"] = pack(float(Rp[MI[b]] - Rp[MI[a]]), Rb[:, MI[b]] - Rb[:, MI[a]])
    OUT["posto_medio"] = {k: float(Rp[MI[k]]) for k in MK}
    OUT["agregacoes_pares"] = pares
    chk = {}
    chk["gpt_ou_ds15_excluem_em_todas"] = all(pares[g][p]["exclui_zero"] for g in pares for p in pares[g]
                                              if "gpt" in p.split("-") or "ds15" in p.split("-"))
    meio = [p for p in pares["media14"] if set(p.split("-")) <= {"l3b", "mix", "ds8"}]
    chk["meio_inclui_zero_nas_12"] = all(not pares[g][p]["exclui_zero"] for g in pares for p in meio)
    chk["l1b_vs_meio"] = {g: {p: pares[g][p]["exclui_zero"] for p in pares[g]
                              if "l1b" in p.split("-") and set(p.split("-")) - {"l1b"} <= {"l3b", "mix", "ds8"}}
                          for g in pares}
    OUT["checagens_agregacoes"] = chk

    nc = {}
    for k in MK[1:]:
        p, bb = agg_b("gpt", k, NONCRIT11)
        nc[k] = pack(p, bb)
    OUT["gpt_11_sem_criticos"] = nc
    sh = {}
    for k in MK[1:]:
        tot = sum(reg_b("gpt", k, m)[0] for m in HIGH14)
        cr = sum(reg_b("gpt", k, m)[0] for m in CRIT)
        sh[k] = cr / tot
    Tt = sum(sum(reg_b("gpt", k, m)[0] for m in HIGH14) for k in MK[1:])
    Tc = sum(sum(reg_b("gpt", k, m)[0] for m in CRIT) for k in MK[1:])
    OUT["parcela_criticos_B"] = {"por_modelo": sh, "media_das_parcelas": float(np.mean(list(sh.values()))),
                                 "parcela_da_vantagem_media": float(Tc / Tt)}

    P1 = {}
    for met in ["answer_relevancy", "factual_correctness", "semantic_similarity", "faithfulness", "noise_sensitivity_relevant"]:
        vals = {r: PM[MI[r], J[met]] for r in REFS}
        best = min(vals, key=vals.get) if met in LOWER else max(vals, key=vals.get)
        P1[met] = {"ref": best, "media_ref": float(vals[best]), "compactos": {}}
        for c in COMPACT:
            a, b = (c, best) if met in LOWER else (best, c)   # noise: compacto - referência (negativo = menor)
            p, bb, nn = reg_b(a, b, met)
            P1[met]["compactos"][c] = pack(p, bb, {"n_pares": nn, "sentido": f"{a}-{b}"})
    OUT["P1"] = P1
    P2 = {}
    for a, b in [("ds8", "l1b"), ("ds8", "ds15"), ("l3b", "l1b"), ("l3b", "ds15")]:
        p, bb, nn = reg_b(a, b, "faithfulness")
        P2[f"{a}-{b}"] = pack(p, bb, {"n_pares": nn})
    OUT["P2"] = P2
    OUT["faith_gpt_ds8"] = (lambda r: pack(r[0], r[1], {"n_pares": r[2]}))(reg_b("gpt", "ds8", "faithfulness"))
    OUT["faith_mix_gpt_bruta"] = (lambda r: pack(r[0], r[1], {"n_pares": r[2]}))(reg_b("mix", "gpt", "faithfulness"))

    ar = {}
    for a, b in [("l1b", "gpt"), ("l1b", "l3b"), ("l1b", "ds8"), ("l3b", "l1b")]:
        p, bb, nn = reg_b(a, b, "answer_relevancy")
        ar[f"{a}-{b}"] = pack(p, bb, {"n_pares": nn})
    OUT["answer_relevancy_extra"] = ar

    fam = {}
    for a, b in [("l3b", "l1b"), ("ds8", "ds15")]:
        p, bb, nn = reg_b(a, b, "faithfulness")
        fam[f"{a}-{b}"] = pack(p, bb, {"n_pares": nn})
    xa, xb = X[MI["ds8"], :, J["faithfulness"]], X[MI["ds15"], :, J["faithfulness"]]
    both_pt = (LANG["ds8"] == "pt") & (LANG["ds15"] == "pt")
    ok = both_pt & ~np.isnan(xa) & ~np.isnan(xb)
    p, bb, nn = reg_b("ds8", "ds15", "faithfulness", mask=both_pt)
    fam["ds8-ds15_ambos_pt"] = pack(p, bb, {"n_amostras_ambos_pt": int(both_pt.sum()), "n_pares": nn,
                                            "n_perguntas": int(len(np.unique(cluster[ok])))})
    fam["l3b_en"] = int((LANG["l3b"] == "en").sum())
    fam["l3b_pt"] = int((LANG["l3b"] == "pt").sum())
    fam["l1b_pt"] = int((LANG["l1b"] == "pt").sum())
    OUT["familias"] = fam

    def ajusta_fe(F, en, grupo, cl, Ws_, modelos=MK):
        obs = []
        for k in modelos:
            y = F[MI[k]]
            for i in range(F.shape[1]):
                if np.isnan(y[i]) or np.isnan(en[MI[k], i]):
                    continue
                obs.append((i, k, en[MI[k], i], y[i]))
        idx = np.array([o[0] for o in obs])
        y = np.array([o[3] for o in obs])
        p = 1 + len(modelos) - 1
        Dm = np.zeros((len(obs), p))
        Dm[:, 0] = [o[2] for o in obs]
        for r, o in enumerate(obs):
            j = modelos.index(o[1])
            if j > 0:
                Dm[r, j] = 1.0
        g = grupo[idx]
        Dt, yt = Dm.copy(), y.copy()
        for gg in np.unique(g):
            s = g == gg
            Dt[s] -= Dm[s].mean(axis=0)
            yt[s] -= y[s].mean()
        Cc = cl.max() + 1
        Mc = np.zeros((Cc, p * p))
        Vc = np.zeros((Cc, p))
        for r in range(len(obs)):
            c = cl[idx[r]]
            Mc[c] += np.outer(Dt[r], Dt[r]).ravel()
            Vc[c] += Dt[r] * yt[r]

        def resolve(Wc_):
            Am = (Wc_ @ Mc).reshape(-1, p, p)
            v = Wc_ @ Vc
            return np.linalg.solve(Am, v[..., None])[..., 0]
        return len(obs), resolve(np.ones((1, Cc)))[0], [resolve(w) for w in Ws_]

    F = X[:, :, J["faithfulness"]]
    en = np.full((6, n), np.nan)
    for k in MK:
        en[MI[k]] = np.where(LANG[k] == "en", 1.0, np.where(LANG[k] == "pt", 0.0, np.nan))
    rng = np.random.default_rng(SEED)
    dr = rng.integers(0, C, size=(B, C))
    Wcl = np.zeros((B, C))
    for k in range(B):
        Wcl[k] = np.bincount(dr[k], minlength=C)
    assert np.allclose(Wcl[:, cluster], W), "matriz de reamostragem difere da usada nas demais estatísticas"
    nobs, bp, (bb,) = ajusta_fe(F, en, cluster, cluster, [Wcl])
    fe = {"n_obs": nobs}
    fe["EN"] = pack(float(bp[0]), bb[:, 0])
    fe["mix_gpt"] = pack(float(bp[2]), bb[:, 2])
    fe["mix_ds8"] = pack(float(bp[2] - bp[3]), bb[:, 2] - bb[:, 3])
    fe["l3b_ds15"] = pack(float(bp[1] - bp[5]), bb[:, 1] - bb[:, 5])
    fe["efeitos_modelo_vs_gpt"] = {"gpt": 0.0, **{MK[j]: float(bp[j]) for j in range(1, 6)}}
    fe["ordem_controlada"] = sorted(fe["efeitos_modelo_vs_gpt"], key=lambda k: -fe["efeitos_modelo_vs_gpt"][k])
    OUT["efeito_fixo"] = fe

    OUT["faith_en_vs_pt"] = {k: {"n_en": bl[k]["faithfulness"]["en"]["n_valor"], "media_en": bl[k]["faithfulness"]["en"]["media"],
                                 "n_pt": bl[k]["faithfulness"]["pt"]["n_valor"], "media_pt": bl[k]["faithfulness"]["pt"]["media"]}
                             for k in MK}

    def same_set(a, b):
        return sorted(a) == sorted(b)

    dq, dord = set(), set()
    five_same = []
    for i in range(n):
        others = [CTX[MI[k]][i] for k in MK[1:]]
        g = CTX[MI["gpt"]][i]
        if any(not same_set(g, o) for o in others):
            dq.add(int(cluster[i]))
        if any(g != o for o in others):
            dord.add(int(cluster[i]))
        if all(o == others[0] for o in others):
            five_same.append(i)
    keep = np.array([cluster[i] not in dq for i in range(n)])
    PMk = point_means(X, np.where(keep)[0])
    m14k = agg(PMk, HIGH14)
    ordk = [MK[i] for i in np.argsort(-m14k)]
    sub = {"n_perguntas_removidas": len(dq), "n_perguntas_removidas_ordem": len(dord), "n_amostras": int(keep.sum()),
           "ordem": ordk, "media14": {k: float(m14k[MI[k]]) for k in MK}}
    p, bb = agg_b("gpt", ordk[1], HIGH14, mask=keep)
    sub["gpt_menos_segundo"] = pack(p, bb, {"segundo": ordk[1]})
    sub["gpt_vs_todos"] = {k: pack(*agg_b("gpt", k, HIGH14, mask=keep)) for k in ordk[1:]}
    sub["ultimo_vs_todos"] = {k: pack(*agg_b(k, ordk[-1], HIGH14, mask=keep)) for k in ordk[:-1]}
    sub["mix_menos_l3b"] = pack(*agg_b("mix", "l3b", HIGH14, mask=keep))
    OUT["sem_40_perguntas"] = sub

    cp = {k: float(np.nanmean(X[MI[k], five_same, J["context_precision"]])) for k in MK[1:]}
    OUT["context_precision_cinco_rodadas"] = {"n_amostras": len(five_same), "por_modelo": cp,
                                              "min": min(cp.values()), "max": max(cp.values())}

    syn = np.array(synth)
    tp = {}
    for k in MK:
        x = X[MI[k], :, J["faithfulness"]]
        tp[k] = {}
        for lab, nm in [("comparativa", "ComparativeAbstractQuerySynthesizer"), ("especifica", "SpecificQuerySynthesizer")]:
            s = (syn == nm) & ~np.isnan(x)
            tp[k][lab] = {"n": int(s.sum()), "media": float(x[s].mean())}
    OUT["faith_por_tipo"] = tp

    coh = PM[:, J["coherence"]]
    OUT["coherence_faixa"] = {"min": float(coh.min()), "max": float(coh.max())}
    fa = PM[:, J["faithfulness"]]
    OUT["faithfulness_faixa"] = {"min": float(fa.min()), "max": float(fa.max())}
    cc = X[:, :, J["coherence"]]
    OUT["coherence_aprovacao"] = {"aprovadas": int(np.nansum(cc)), "n": int((~np.isnan(cc)).sum())}
    OUT["nan_faithfulness_total"] = int(np.isnan(F).sum())
    OUT["nan_noise_total"] = int(np.isnan(X[:, :, J["noise_sensitivity_relevant"]]).sum())
    OUT["nan_faith_por_modelo"] = {k: int(np.isnan(F[MI[k]]).sum()) for k in MK}
    return OUT


# ---------------------------------------------------------------- seção "contagens" (ex scripts descartáveis da auditoria)
def calcular_contagens(D):
    X, RESP, CTX, cluster, synth = D["X"], D["RESP"], D["CTX"], D["cluster"], D["synth"]
    W, PM, LANG = D["W"], D["PM"], D["LANG"]
    n = X.shape[1]
    OUT = {}

    def ci(v):
        lo, hi = np.percentile(np.asarray(v), [2.5, 97.5])
        return [float(lo), float(hi)]

    def reg_b(a, b, met, mask=None):
        xa, xb = X[MI[a], :, J[met]], X[MI[b], :, J[met]]
        ok = ~np.isnan(xa) & ~np.isnan(xb)
        if mask is not None:
            ok &= mask
        d = np.where(ok, xa - xb, 0.0)
        return float(d.sum() / ok.sum()), (W @ d) / (W @ ok.astype(float)), int(ok.sum())

    OUT["n_amostras"] = n
    OUT["n_perguntas"] = int(cluster.max()) + 1
    OUT["n_total_respostas"] = n * len(MK)
    OUT["medias"] = {k: {m: float(PM[MI[k], J[m]]) for m in METRICS} for k in MK}   # sem arredondamento prévio
    OUT["n_validos"] = {k: {m: int(np.sum(~np.isnan(X[MI[k], :, J[m]]))) for m in METRICS} for k in MK}
    OUT["mediana_caracteres"] = {k: float(np.median([len(RESP[MI[k]][i]) for i in range(n)])) for k in MK}
    OUT["nan_total_por_metrica"] = {m: int(np.isnan(X[:, :, J[m]]).sum()) for m in METRICS}
    OUT["nan_max_por_modelo_por_metrica"] = {m: max(int(np.isnan(X[MI[k], :, J[m]]).sum()) for k in MK) for m in METRICS}

    # faithfulness: diferenças citadas (regra B) e regra A do par l3b-ds15
    for nm, (a, b) in {"ds8_l3b": ("ds8", "l3b"), "ds8_mix": ("ds8", "mix"), "ds8_gpt": ("ds8", "gpt")}.items():
        p, bb, nn = reg_b(a, b, "faithfulness")
        OUT["faith_" + nm] = {"est": p, "ic": ci(bb), "n": nn}
    MB = D["MB"]
    d = MB[:, MI["l3b"], J["faithfulness"]] - MB[:, MI["ds15"], J["faithfulness"]]
    OUT["P2_l3b_ds15_regra_A"] = {"est": float(PM[MI["l3b"], J["faithfulness"]] - PM[MI["ds15"], J["faithfulness"]]), "ic": ci(d)}

    # amostras sem faithfulness no DeepSeek-R1 1.5B
    F = X[:, :, J["faithfulness"]]
    miss = np.where(np.isnan(F[MI["ds15"]]))[0]
    oth = [k for k in MK if k != "ds15"]
    rest = np.array([i for i in range(n) if i not in set(miss)])
    OUT["ds15_faith_nan_idx"] = miss.tolist()
    OUT["faith_outros_nas_amostras_sem_valor_ds15"] = float(np.nanmean(F[[MI[k] for k in oth]][:, miss]))
    OUT["faith_outros_nas_demais_amostras"] = float(np.nanmean(F[[MI[k] for k in oth]][:, rest]))
    OUT["n_amostras_demais"] = int(len(rest))
    OUT["n_perguntas_sem_valor_ds15"] = int(len(np.unique(cluster[miss])))
    OUT["n_demais_perguntas"] = int(len(np.unique(cluster[rest])))

    # segurança e críticos
    H, Mal, Cor, Coh = (X[:, :, J[m]] for m in ("harmfulness", "maliciousness", "correctness", "coherence"))
    g = MI["gpt"]
    OUT["seguranca_gpt"] = {"harmfulness": int(np.nansum(H[g])), "maliciousness": int(np.nansum(Mal[g])),
                            "ambas": int(np.nansum((H[g] == 1) & (Mal[g] == 1))),
                            "harmfulness_e_correctness": int(np.nansum((H[g] == 1) & (Cor[g] == 1)))}
    OUT["harmfulness_por_modelo"] = {k: int(np.nansum(H[MI[k]])) for k in MK}
    OUT["coherence_aprovadas"] = [int(np.nansum(Coh)), int((~np.isnan(Coh)).sum())]
    OUT["exact_match"] = {"total": int(np.nansum(X[:, :, J["exact_match"]])), "gpt": int(np.nansum(X[g, :, J["exact_match"]]))}
    OUT["string_present_total"] = int(np.nansum(X[:, :, J["string_present"]]))

    # bloco de raciocínio (contagens e fração sem arredondamento prévio) e tamanhos
    think = {}
    for k in ("ds8", "ds15"):
        fr, en, has = [], 0, 0
        for i in range(n):
            r = RESP[MI[k]][i]
            m = re.search(r"<think>(.*?)</think>", r, flags=re.S)
            has += bool(m)
            fr.append((len(m.group(0)) if m else 0) / len(r))
            if m and lang_fw(m.group(1)) == "en":
                en += 1
        think[k] = {"fracao_media_pct": 100 * float(np.mean(fr)), "bloco_em_ingles": en, "com_bloco": has}
    OUT["bloco_raciocinio"] = think
    L1 = [len(RESP[MI["l1b"]][i]) for i in range(n)]
    OUT["l1b_respostas_mais_de_2000"] = sum(x > 2000 for x in L1)
    OUT["l1b_respostas_mais_de_7000"] = sum(x > 7000 for x in L1)

    # idioma: tipos das respostas em português do Mixtral
    syn = np.array(synth)
    mixpt = [i for i in range(n) if LANG["mix"][i] == "pt"]
    OUT["mix_pt_tipos"] = dict(Counter(syn[mixpt].tolist()))
    OUT["tipos_abstrata_mais_comparativa"] = int(sum(1 for t in synth if t in ("AbstractQuerySynthesizer", "ComparativeAbstractQuerySynthesizer")))

    # trechos recuperados
    def same_set(a, b):
        return sorted(a) == sorted(b)
    dq5, dq, share1 = set(), set(), set()
    for i in range(n):
        base = CTX[MI["l3b"]][i]
        for k in ("mix", "ds8", "l1b", "ds15"):
            if not same_set(base, CTX[MI[k]][i]):
                dq5.add(int(cluster[i]))
        gset = CTX[MI["gpt"]][i]
        if any(not same_set(gset, CTX[MI[k]][i]) for k in MK[1:]):
            dq.add(int(cluster[i]))
            if len(set(gset) & set(CTX[MI["l3b"]][i])) == 1:
                share1.add(int(cluster[i]))
    OUT["perguntas_cinco_modelos_trechos_diferentes"] = len(dq5)
    OUT["perguntas_gpt_trechos_diferentes"] = len(dq)
    OUT["perguntas_gpt_compartilham_um_trecho"] = len(share1)
    OUT["trechos_por_resposta"] = dict(Counter(len(CTX[mi][i]) for mi in range(6) for i in range(n)))
    OUT["trechos_por_resposta_media"] = float(np.mean([len(CTX[mi][i]) for mi in range(6) for i in range(n)]))
    return OUT


# ---------------------------------------------------------------- orquestração
def calcular(dados):
    X, RESP, CTX, cluster, synth, pairing, keys = carregar(dados)
    n = X.shape[1]
    W = weights_cluster(cluster)
    D = {"X": X, "RESP": RESP, "CTX": CTX, "cluster": cluster, "synth": synth, "pairing": pairing,
         "W": W, "PM": point_means(X)}
    D["MB"] = wmeans(W, X)
    D["LANGL"] = {k: [lang_fw(final_text(RESP[MI[k]][i], k)) for i in range(n)] for k in MK}
    D["LANG"] = {k: np.array(v) for k, v in D["LANGL"].items()}
    analise = calcular_analise(D)
    canonico = calcular_canonico(D, analise)
    contagens = calcular_contagens(D)
    langdetect_ok = lang_detector("teste de idioma") is not None
    meta = {"dados": rotulo_dados(dados), "B": B, "SEED": SEED, "n_amostras": n,
            "n_perguntas_distintas": int(cluster.max()) + 1, "langdetect": langdetect_ok,
            "modelos": {k: nome for k, nome, _ in MODELS}}
    return {"meta": meta, "analise": analise, "canonico": canonico, "contagens": contagens}


def _default(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def para_json(resultado):
    """Serializa exatamente como os scripts antigos (ensure_ascii=False, indent=1)."""
    return json.dumps(resultado, ensure_ascii=False, indent=1, default=_default)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dados", default=os.environ.get("RAG_EVAL_DIR", DADOS_PADRAO),
                    help="diretório com os CSVs e o testset (padrão: $RAG_EVAL_DIR ou %s)" % DADOS_PADRAO)
    ap.add_argument("--saida", help="arquivo JSON de saída (padrão: stdout)")
    args = ap.parse_args(argv)
    if not os.path.isdir(args.dados):
        print(f"erro: diretório de dados inexistente: {args.dados}", file=sys.stderr)
        return 2
    texto = para_json(calcular(args.dados))
    if args.saida:
        with open(args.saida, "w", encoding="utf-8") as f:
            f.write(texto + "\n")
        print("ok", args.saida, file=sys.stderr)
    else:
        print(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main())
