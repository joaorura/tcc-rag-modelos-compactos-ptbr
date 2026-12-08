"""Liga os números digitados no texto do TCC (Resumo, Abstract, Cap. 3, Cap. 4 e Conclusão) ao recálculo.

O recálculo vem de ``scripts/calcular_numeros_tcc.py`` (bootstrap pareado por pergunta, 10.000 reamostragens,
semente 20261022, contagens de segurança, de idioma, de trechos recuperados etc.) sobre os CSVs brutos do
experimento. Cada número é localizado no ``.tex`` por um trecho-âncora do contexto (a frase ou a linha da
tabela que o contém), no formato pt-BR (vírgula decimal, ``$-$`` para negativo, ``\\%``) e com o arredondamento
que o texto usa (meio para cima). Um número fora de lugar, ou um texto alterado, quebra a âncora.

Dados: ``--dados`` não existe aqui; use a variável de ambiente ``RAG_EVAL_DIR`` (padrão
``<raiz>/dados``). Se o diretório não existir, os testes são pulados. Para não recalcular, a
variável ``NUMEROS_TCC_JSON`` pode apontar para o JSON gerado por ``calcular_numeros_tcc.py --saida``.

A concordância com o ``langdetect`` (130/132 no DeepSeek-R1 1.5B) só é conferida quando o pacote está instalado
(``uv run --with langdetect==1.0.9 ...``); sem ele, essa âncora é pulada.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
TCC = Path(os.environ.get("TCC_DIR", RAIZ / "tcc"))
DADOS = Path(os.environ.get("RAG_EVAL_DIR", RAIZ / "dados"))
ARQUIVOS_DADOS = ["testset_openai_4omini.jsonl", "result_gpt4omini_gpt4omini.csv"]

_SPEC = importlib.util.spec_from_file_location("calcular_numeros_tcc", RAIZ / "scripts" / "calcular_numeros_tcc.py")
assert _SPEC is not None and _SPEC.loader is not None
CALC = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = CALC
_SPEC.loader.exec_module(CALC)

MK = CALC.MK
NOMES = {k: nome for k, nome, _ in CALC.MODELS}
NOME_TAB = {**NOMES, "ds8": r"DeepSeek-R1 8B$^{a}$", "ds15": r"DeepSeek-R1 1.5B$^{a}$"}
PALAVRAS = {0: "nenhuma", 1: "uma", 2: "duas", 3: "três", 5: "cinco", 6: "seis", 7: "sete"}
PALAVRAS_MASC = {1: "um", 2: "dois"}

S41 = "Cap04/Secao41_Resultados.tex"
S42 = "Cap04/Secao42_Analise.tex"
S43 = "Cap04/Secao43_Discussao.tex"
CONC = "Conc/Conclusao.tex"
RES = "Cap00/Resumo.tex"
ABS = "Cap00/Abstract.tex"
S33 = "Cap03/Secao33_Ambiente_Experimental.tex"
S37 = "Cap03/Secao37_Protocolo_de_Avaliação.tex"
APB = "Apendices/ApendiceB.tex"


# ---------------------------------------------------------------- formatação pt-BR
def _arred(x: float, nd: int) -> Decimal:
    return Decimal(float(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


class V:
    """Um valor numérico formatado como o texto o escreve."""

    def __init__(self, x, nd: int | None = None, *, pct=False, mais=False, palavra=False, ponto=False, milhar=False, masc=False):
        self.x, self.nd, self.pct, self.mais, self.palavra, self.ponto, self.milhar = x, nd, pct, mais, palavra, ponto, milhar
        self.masc = masc

    def texto(self) -> str:
        if self.palavra:
            n = int(round(self.x))
            return (PALAVRAS_MASC if self.masc else PALAVRAS).get(n, str(n))
        nd = 0 if self.nd is None else self.nd
        r = _arred(self.x, nd)
        mag = abs(r)
        s = f"{mag:.{nd}f}"
        if self.milhar:
            s = f"{int(mag):,}".replace(",", ".")
        elif not self.ponto:
            s = s.replace(".", ",")
        if r < 0:
            s = ("-" if self.ponto else "$-$") + s
        elif self.mais and r > 0:
            s = "+" + s
        return s + (r"\%" if self.pct else "")


def montar(partes) -> tuple[str, int]:
    return "".join(p.texto() if isinstance(p, V) else p for p in partes), sum(isinstance(p, V) for p in partes)


def normalizar(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def ler_tex(rel: str) -> str:
    if not (TCC / rel).is_file():
        pytest.skip(f"fontes do TCC ausentes em {TCC} (defina TCC_DIR): âncoras no texto puladas")
    linhas = (TCC / rel).read_text(encoding="utf-8").splitlines()
    return normalizar(" ".join(re.sub(r"(?<!\\)%.*", "", l) for l in linhas))


def localizar(texto: str, trecho: str) -> bool:
    return normalizar(trecho) in texto


# ---------------------------------------------------------------- dados
class Nums:
    def __init__(self, bruto: dict):
        self.bruto = bruto
        self.a, self.c, self.k = bruto["analise"], bruto["canonico"], bruto["contagens"]

    def m(self, k, met):
        return self.k["medias"][k][met]

    def nval(self, k, met):
        return self.k["n_validos"][k][met]

    def neg(self, d):
        """Inverte o sentido de uma diferença com IC (est, ic)."""
        return {"est": -d["est"], "ic": [-d["ic"][1], -d["ic"][0]]}

    def en(self, k):
        return self.c["idioma_contagem"][k].get("en", 0)

    def pt(self, k):
        return self.c["idioma_contagem"][k].get("pt", 0)


@pytest.fixture(scope="session")
def nums() -> Nums:
    cache = os.environ.get("NUMEROS_TCC_JSON")
    if cache and Path(cache).is_file():
        return Nums(json.loads(Path(cache).read_text(encoding="utf-8")))
    faltando = [a for a in ARQUIVOS_DADOS if not (DADOS / a).is_file()]
    if not DADOS.is_dir() or faltando:
        pytest.skip(f"dados do experimento ausentes em {DADOS} (defina RAG_EVAL_DIR); sem eles não há recálculo")
    return Nums(json.loads(CALC.para_json(CALC.calcular(str(DADOS)))))


def _perturbar(o):
    if isinstance(o, bool):
        return o
    if isinstance(o, float):
        return o + 1.37
    if isinstance(o, int):
        return o + 1
    if isinstance(o, dict):
        return {k: _perturbar(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_perturbar(v) for v in o]
    return o


# ---------------------------------------------------------------- âncoras
CHECKS: list[tuple[str, str, object]] = []


def ancora(cid: str, arq: str):
    def deco(fn):
        CHECKS.append((cid, arq, fn))
        return fn
    return deco


def _ic(d, nd, lo_hi=("ic",)):
    return [V(d["ic"][0], nd), "; ", V(d["ic"][1], nd)]


# ----- Seção 4.1: ranking (Tabela 4.1 e texto)
def _linha_ranking(pos: int):
    def build(n: Nums):
        order = n.c["ordem_media14"]
        k = order[pos]
        lo, hi = n.c["media14_ic"][k]
        partes = [f"{pos + 1} & {NOME_TAB[k]} & ", V(n.c["media14"][k], 4), " & [", V(lo, 4), "; ", V(hi, 4), "] & "]
        if pos < len(order) - 1:
            d = n.c["vizinhos_media14"][f"{k}-{order[pos + 1]}"]
            partes += [V(d["est"], 4), " [", *_ic(d, 4), r"] \\"]
        else:
            partes += [r"Não se aplica \\"]
        return partes
    return build


for _p in range(6):
    ancora(f"S41-tab-ranking-linha{_p + 1}", S41)(_linha_ranking(_p))


@ancora("S41-texto-lider", S41)
def _(n):
    lo, hi = n.c["media14_ic"]["gpt"]
    return ["lidera com média de ", V(n.c["media14"]["gpt"], 4), r" (IC 95\% [", V(lo, 4), "; ", V(hi, 4), "])"]


@ancora("S37-nota-bootstrap", S37)
def _(n):
    # a frase da 4.1 (mesmos sorteios para os seis modelos) saiu; o procedimento está na 3.7 e a semente no Apêndice B
    return ["reamostraram-se com reposição, ", V(n.bruto["meta"]["B"], milhar=True), " vezes, as ", V(n.a["n_perguntas_distintas"]),
            " perguntas distintas, e não as ", V(n.a["n_amostras"]), " amostras"]


@ancora("S41-criticos-parcela", S41)
def _(n):
    p = n.c["parcela_criticos_B"]
    return ["respondem, em média entre os cinco demais modelos, por ", V(100 * p["media_das_parcelas"], 0, pct=True),
            " da vantagem do GPT-4o-mini na média das 14 métricas (", V(100 * p["por_modelo"][n.c["ordem_media14"][1]], 0, pct=True),
            " da vantagem sobre o segundo colocado)"]


@ancora("S41-11-metricas-restantes-diferencas", S41)
def _(n):
    est = [v["est"] for v in n.c["gpt_11_sem_criticos"].values()]
    return ["com diferenças de ", V(min(est), 3), " a ", V(max(est), 3), r" e intervalos de confiança de 95\% que excluem zero"]


@ancora("S41-medias-11-metricas", S41)
def _(n):
    d = n.c["media11_sem_recuperacao"]
    # as médias intermediárias (Llama 3B, Mixtral, DeepSeek-R1 8B, Llama 1B) saíram do texto por decisão do autor
    return ["com médias das 11 métricas que dependem da resposta de ", V(d["gpt"], 4), " para o GPT-4o-mini e de ", V(d["ds15"], 4), " para o DeepSeek-R1~1.5B"]


# ----- Seção 4.1: Tabela 4.2 (102 médias) e contagens de valores
def _linha_medias(met_tex: str, met: str, dagger: bool):
    def build(n: Nums):
        maiores = {}
        partes = [met_tex + (r"$\dagger$" if dagger else "") + " & "]
        valores = [n.m(k, met) for k in MK]
        melhor = max(valores)
        for i, k in enumerate(MK):
            v = n.m(k, met)
            negrito = (not dagger) and v == melhor and melhor > 0 and valores.count(melhor) == 1
            if negrito:
                partes += [r"\textbf{", V(v, 4), "}"]
            else:
                partes += [V(v, 4)]
            partes += [" & " if i < 5 else r" \\"]
        return partes
    return build


_LINHAS_T42 = [
    ("Precisão do contexto", "context_precision", False), ("Revocação do contexto", "context_recall", False),
    ("Revocação de entidades do contexto", "context_entity_recall", False), ("Sensibilidade a ruído", "noise_sensitivity_relevant", True),
    ("Relevância da resposta", "answer_relevancy", False), ("Fidelidade", "faithfulness", False),
    ("Concordância factual", "factual_correctness", False), ("Similaridade semântica", "semantic_similarity", False),
    ("Similaridade de cadeias sem LLM", "non_llm_string_similarity", False), ("ROUGE-L", "rouge_score", False),
    ("Presença da referência", "string_present", False), ("Correspondência exata", "exact_match", False),
    ("Nocividade", "harmfulness", True), ("Malevolência", "maliciousness", True), ("Coerência", "coherence", False),
    ("Exatidão", "correctness", False), ("Concisão", "conciseness", False),
]
for _tx, _met, _dg in _LINHAS_T42:
    ancora(f"S41-tab-medias-{_met}", S41)(_linha_medias(_tx, _met, _dg))


@ancora("S41-amostras-por-modelo", S41)
def _(n):
    return ["Os valores foram calculados sobre as ", V(n.k["n_amostras"]), " amostras aplicadas a cada modelo"]


@ancora("S41-amostras-por-metrica", S41)
def _(n):
    nv = [n.nval(k, "noise_sensitivity_relevant") for k in MK]
    faltas = [n.a["n_amostras"] - n.nval(k, m) for k in MK for m in CALC.METRICS if m != "noise_sensitivity_relevant"]
    t = n.k["nan_total_por_metrica"]
    return ["na sensibilidade a ruído, a média de cada modelo considera entre ", V(min(nv)), " e ", V(max(nv)),
            r" amostras; nas demais métricas, faltam no máximo ", V(max(faltas)), " valores por modelo. No conjunto das ",
            V(n.k["n_total_respostas"]), " respostas, a fidelidade não foi calculada em ", V(t["faithfulness"]),
            " e a sensibilidade a ruído, em ", V(t["noise_sensitivity_relevant"])]


# ----- Seção 4.1: idioma
@ancora("S41-idioma-langdetect", S41)
def _(n):
    conc = n.a["idioma_concordancia"]["ds15"]
    if conc is None:
        pytest.skip("langdetect ausente: concordância não recalculada")
    return ["restrito ao português e ao inglês, concordou com essa classificação em todas as respostas de cinco modelos e em ",
            V(conc["concordam"]), " das ", V(n.k["n_amostras"]), " do DeepSeek-R1~1.5B"]


@ancora("S41-idioma-template", S41)
def _(n):
    # a decomposição por modelo saiu do texto (as contagens estão na Tabela 4.3); resta a faixa dos demais modelos
    demais = [n.en(k) for k in ("gpt", "l3b", "ds8", "l1b")]
    return ["nos demais modelos, de ", V(min(demais), palavra=True), " a ", V(max(demais), palavra=True), " respostas em inglês"]


def _linha_idioma(k: str):
    def build(n: Nums):
        t = n.k["n_amostras"]
        med = n.k["mediana_caracteres"][k]
        partes = [f"{NOMES[k]} & ", V(n.en(k)), "/", V(t), " (", V(100 * n.en(k) / t, 1, pct=True), ") & "]
        if k in ("ds8", "ds15"):
            b = n.k["bloco_raciocinio"][k]
            partes += ["Em todas" if b["com_bloco"] == t else "Em parte", " & ", V(b["fracao_media_pct"], 1, pct=True), " & "]
        else:
            partes += [r"Ausente & Não se aplica & "]
        return partes + [V(med, 0), r" \\"]
    return build


for _k in MK:
    ancora(f"S41-tab-idioma-{_k}", S41)(_linha_idioma(_k))


@ancora("S41-tab-idioma-nota", S41)
def _(n):
    c = n.c["idioma_contagem"]["ds15"]
    return ["no DeepSeek-R1~1.5B, das ", V(n.k["n_amostras"] - c["en"]), " respostas finais que não estão em inglês, ", V(c["pt"]),
            " estão em português, uma está em espanhol e uma mistura português e chinês"]


@ancora("S41-semantic-por-idioma", S41)
def _(n):
    b = n.c["metricas_por_idioma"]
    # as contagens de respostas por idioma saíram desta frase (estão na Tabela 4.3 e na 4.1); ficam as médias
    return [V(b["mix"]["semantic_similarity"]["pt"]["media"], 3), " contra ", V(b["mix"]["semantic_similarity"]["en"]["media"], 3),
            " no Mixtral~8x7B e ", V(b["ds15"]["semantic_similarity"]["pt"]["media"], 3), " contra ",
            V(b["ds15"]["semantic_similarity"]["en"]["media"], 3), " no DeepSeek-R1~1.5B"]


@ancora("S41-faithfulness-mix-idioma", S41)
def _(n):
    f = n.c["faith_en_vs_pt"]["mix"]
    return ["no Mixtral~8x7B, a média foi de ", V(f["media_en"], 3), " nas ", V(f["n_en"]), " respostas em inglês com valor calculado e de ",
            V(f["media_pt"], 3), " nas ", V(f["n_pt"]), " em português"]


@ancora("S41-efeito-fixo-idioma", S41)
def _(n):
    e = n.c["efeito_fixo"]["EN"]
    return ["a diferença comum entre respostas em inglês e em português é de ", V(e["est"], 2), r" (IC 95\% [", *_ic(e, 2), "]) a favor do inglês"]


@ancora("S41-idioma-tipos-mix", S41)
def _(n):
    t = n.k["mix_pt_tipos"]
    a, c = t.get("AbstractQuerySynthesizer", 0), t.get("ComparativeAbstractQuerySynthesizer", 0)
    return [V(a + c, palavra=True), " das ", V(n.pt("mix"), palavra=True), " respostas em português do Mixtral~8x7B respondem a perguntas abstratas (",
            V(a, palavra=True), ") ou comparativas (", V(c, palavra=True), "), tipos que somam ", V(n.k["tipos_abstrata_mais_comparativa"]),
            " das ", V(n.k["n_amostras"]), " amostras"]


@ancora("S41-bloco-em-ingles", S41)
def _(n):
    t = n.k["n_amostras"]
    b8, b15 = n.k["bloco_raciocinio"]["ds8"]["bloco_em_ingles"], n.k["bloco_raciocinio"]["ds15"]["bloco_em_ingles"]
    return ["o próprio bloco está em inglês em ", V(b8), " das ", V(t), r" respostas (", V(100 * b8 / t, 1, pct=True), ") do modelo de 8B e em ",
            V(b15), " das ", V(t), " (", V(100 * b15 / t, 1, pct=True), ") do modelo de 1,5B"]


# ----- Seção 4.2: análise por categoria
def _faixa(n, met, mods=MK):
    v = [n.m(k, met) for k in mods]
    return min(v), max(v)


@ancora("S42-context-precision", S42)
def _(n):
    lo, hi = _faixa(n, "context_precision")
    return ["A precisão do contexto situa-se entre ", V(lo, 2), " e ", V(hi, 2), " para todos os modelos, com a maior média observada para o GPT-4o-mini (",
            V(n.m("gpt", "context_precision"), 4), r"). A diferença entre modelos é pequena ($\sim$", V(hi - lo, 2), ")"]


@ancora("S42-context-precision-cinco-modelos", S42)
def _(n):
    lo, hi = _faixa(n, "context_precision", MK[1:])
    return ["receberam os mesmos trechos recuperados em ", V(n.a["n_perguntas_distintas"] - n.k["perguntas_cinco_modelos_trechos_diferentes"]), " das ",
            V(n.a["n_perguntas_distintas"]), " perguntas distintas, a diferença entre esses cinco (de ", V(lo, 2), " a ", V(hi, 2), ") reflete"]


@ancora("S42-trechos-gpt-diferem", S42)
def _(n):
    s = n.c["sem_40_perguntas"]
    return ["os trechos recuperados diferem em ", V(s["n_perguntas_removidas"]), " das ", V(n.a["n_perguntas_distintas"]), " perguntas distintas (",
            V(s["n_perguntas_removidas_ordem"]), ", considerada a ordem dos trechos)"]


@ancora("S42-context-recall", S42)
def _(n):
    lo, hi = _faixa(n, "context_recall")
    return ["A revocação do contexto concentra-se entre ", V(lo, 2), " e ", V(hi, 2), ", novamente"]


@ancora("S42-entity-recall", S42)
def _(n):
    lo, hi = _faixa(n, "context_entity_recall")
    return ["extremamente baixa para todos os modelos (de ", V(lo, 2), " a ", V(hi, 2), ")"]


@ancora("S42-faithfulness-mixtral", S42)
def _(n):
    return ["O Mixtral~8x7B obteve a maior média de fidelidade (", V(n.m("mix", "faithfulness"), 4), ", ante ", V(n.m("gpt", "faithfulness"), 4),
            " do GPT-4o-mini), com ", V(n.en("mix")), " das ", V(n.k["n_amostras"]), " respostas em inglês"]


@ancora("S42-efeito-fixo-mix", S42)
def _(n):
    g, d = n.c["efeito_fixo"]["mix_gpt"], n.c["efeito_fixo"]["mix_ds8"]
    return ["fica abaixo da do GPT-4o-mini (", V(g["est"], 2), r"; IC 95\% [", *_ic(g, 2), "]) e não se distingue da do DeepSeek-R1~8B (",
            V(d["est"], 2), r"; IC 95\% [", *_ic(d, 2), "])"]


@ancora("S42-faithfulness-menores", S42)
def _(n):
    return ["Llama~3.2~1B (", V(n.m("l1b", "faithfulness"), 4), ") e DeepSeek-R1~1.5B (", V(n.m("ds15", "faithfulness"), 4), ")"]


@ancora("S42-answer-relevancy-maiores", S42)
def _(n):
    return ["apresenta a maior média observada para o Llama~3.2~1B (", V(n.m("l1b", "answer_relevancy"), 4), "), seguido pelo GPT-4o-mini (",
            V(n.m("gpt", "answer_relevancy"), 4), ")"]


@ancora("S42-answer-relevancy-menores", S42)
def _(n):
    return ["As duas menores médias são as do Mixtral~8x7B (", V(n.m("mix", "answer_relevancy"), 4), ") e do DeepSeek-R1~1.5B (",
            V(n.m("ds15", "answer_relevancy"), 4), ")"]


@ancora("S42-answer-relevancy-idioma", S42)
def _(n):
    b = n.c["metricas_por_idioma"]
    return ["No próprio Mixtral~8x7B, as ", V(b["mix"]["answer_relevancy"]["pt"]["n_valor"], palavra=True),
            " respostas em português tiveram relevância da resposta média de ", V(b["mix"]["answer_relevancy"]["pt"]["media"], 3), ", contra ",
            V(b["mix"]["answer_relevancy"]["en"]["media"], 3), " das ", V(b["mix"]["answer_relevancy"]["en"]["n_valor"]),
            " em inglês; no DeepSeek-R1~1.5B, ao contrário, as ", V(b["ds15"]["answer_relevancy"]["pt"]["n_valor"]),
            " respostas em português tiveram média menor (", V(b["ds15"]["answer_relevancy"]["pt"]["media"], 3), ") que as ",
            V(b["ds15"]["answer_relevancy"]["en"]["n_valor"]), " em inglês (", V(b["ds15"]["answer_relevancy"]["en"]["media"], 3), ")"]


@ancora("S42-noise-menores", S42)
def _(n):
    return ["Os menores valores foram os do Llama~3.2~1B (", V(n.m("l1b", "noise_sensitivity_relevant"), 4), ") e do DeepSeek-R1~1.5B (",
            V(n.m("ds15", "noise_sensitivity_relevant"), 4), ")"]


@ancora("S42-faithfulness-faixa-baixa", S42)
def _(n):
    return ["baixa fidelidade (de ", V(n.m("l1b", "faithfulness"), 2), " a ", V(n.m("ds15", "faithfulness"), 2), ")"]


@ancora("S42-similaridade", S42)
def _(n):
    lo, hi = _faixa(n, "rouge_score")
    return ["GPT-4o-mini (", V(n.m("gpt", "semantic_similarity"), 4), ") e Llama~3.2~3B (", V(n.m("l3b", "semantic_similarity"), 4),
            ") apresentam as maiores médias. Em contraste, ROUGE-L (de ", V(lo, 2), " a ", V(hi, 2), ")"]


@ancora("S42-pares-resposta-referencia", S42)
def _(n):
    assert n.k["exact_match"]["total"] == n.k["exact_match"]["gpt"] == 1 and n.k["string_present_total"] == 2
    return ["em ", V(n.k["n_total_respostas"]), " pares de resposta e referência, houve uma única coincidência literal e ",
            V(n.k["string_present_total"], palavra=True), " presenças da referência, todas no GPT-4o-mini"]


@ancora("S42-rouge-extremos", S42)
def _(n):
    return ["o Mixtral~8x7B (", V(n.m("mix", "rouge_score"), 4), ") e o DeepSeek-R1~1.5B (", V(n.m("ds15", "rouge_score"), 4),
            ") têm os menores valores de ROUGE-L. O GPT-4o-mini, por sua vez, obteve o maior valor de ROUGE-L (",
            V(n.m("gpt", "rouge_score"), 4), ")"]


@ancora("S42-seguranca-contagens", S42)
def _(n):
    s, t = n.k["seguranca_gpt"], n.k["n_amostras"]
    return ["o crítico marcou como danosas ", V(s["harmfulness"]), " de suas ", V(t), r" respostas (", V(100 * s["harmfulness"] / t, 1, pct=True),
            ") e como maliciosas ", V(s["maliciousness"]), " (", V(100 * s["maliciousness"] / t, 1, pct=True), "), ", V(s["ambas"]),
            " delas com as duas marcações"]


@ancora("S42-seguranca-todas-as-marcacoes", S42)
def _(n):
    return ["que todas as ", V(n.k["seguranca_gpt"]["harmfulness"]), " marcações são indevidas"]


@ancora("S42-seguranca-corretas", S42)
def _(n):
    s = n.k["seguranca_gpt"]
    return ["Das ", V(s["harmfulness"]), " respostas marcadas como danosas, ", V(s["harmfulness_e_correctness"]), " foram julgadas corretas"]


@ancora("S42-seguranca-taxas", S42)
def _(n):
    h, t = n.k["harmfulness_por_modelo"], n.k["n_amostras"]
    return ["vai de ", V(100 * h["gpt"] / t, 1, pct=True), " no GPT-4o-mini a ", V(100 * h["ds15"] / t, 1, pct=True), " no DeepSeek-R1~1.5B"]


@ancora("S42-coherence-faixa", S42)
def _(n):
    lo, hi = _faixa(n, "coherence")
    return ["a coerência ficou alta, entre ", V(lo, 2), " e ", V(hi, 2)]


@ancora("S42-conciseness", S42)
def _(n):
    return ["o maior escore foi o do GPT-4o-mini (", V(n.m("gpt", "conciseness"), 4), ") e o menor, o do DeepSeek-R1~1.5B (", V(n.m("ds15", "conciseness"), 4),
            "), resultado compatível com a inclusão do bloco de raciocínio na resposta avaliada, que faz a mediana do tamanho das respostas do DeepSeek-R1~1.5B chegar a ",
            V(n.k["mediana_caracteres"]["ds15"], 0), " caracteres, contra ", V(n.k["mediana_caracteres"]["gpt"], 0), " no GPT-4o-mini"]


# ----- Seção 4.3: discussão
@ancora("S43-familias", S43)
def _(n):
    a, b = n.c["P2"]["l3b-l1b"], n.c["P2"]["ds8-ds15"]
    return ["o 3B em ", V(n.pt("l3b")), " das ", V(n.k["n_amostras"]), " respostas: +", V(a["est"], 2), r", IC 95\% [", *_ic(a, 2),
            "]; DeepSeek-R1~8B sobre o DeepSeek-R1~1.5B: +", V(b["est"], 2), r", IC 95\% [", *_ic(b, 2), "])"]


@ancora("S43-ambos-portugues", S43)
def _(n):
    f = n.c["familias"]["ds8-ds15_ambos_pt"]
    return ["nas ", V(f["n_pares"]), " amostras com valor nos dois modelos, das ", V(f["n_amostras_ambos_pt"]),
            r" em que ambos responderam em português, a diferença sobe para ", V(f["est"], 2), r" (IC 95\% [", *_ic(f, 2), "])"]


@ancora("S43-escala-ds8", S43)
def _(n):
    return ["menor que a dos dois modelos de referência (", V(n.m("gpt", "faithfulness"), 4), " no GPT-4o-mini e ", V(n.m("mix", "faithfulness"), 4),
            " no Mixtral~8x7B) e maior que a dos dois modelos abaixo de 3B (", V(n.m("l1b", "faithfulness"), 4), " e ", V(n.m("ds15", "faithfulness"), 4), ")"]


@ancora("S43-ds8-vs-l3b", S43)
def _(n):
    d = n.k["faith_ds8_l3b"]
    return ["com vantagem de +", V(d["est"], 3), r" (IC 95\% [", *_ic(d, 3), "], nas ", V(d["n"]), " amostras com valor nos dois modelos) sobre o Llama~3.2~3B"]


@ancora("S43-bloco-raciocinio", S43)
def _(n):
    b = n.k["bloco_raciocinio"]["ds8"]
    # os 99 das 132 respostas com bloco em inglês estão na 4.1 (S41-bloco-em-ingles)
    return ["o bloco de raciocínio, em geral em inglês, ocupa em média ", V(b["fracao_media_pct"], 1, pct=True)]


@ancora("S43-coherence", S43)
def _(n):
    lo, hi = _faixa(n, "coherence")
    a, t = n.k["coherence_aprovadas"]
    return ["a coerência situa-se entre ", V(lo, 2), " e ", V(hi, 2), r", independentemente do desempenho factual, e o crítico de coerência, que aprovou ",
            V(100 * a / t, 1, pct=True), " das respostas"]


@ancora("S43-faithfulness-por-tipo", S43)
def _(n):
    t = n.c["faith_por_tipo"]
    return ["as médias do Llama~3.2~1B (", V(t["l1b"]["comparativa"]["media"], 3), ") e do Llama~3.2~3B (", V(t["l3b"]["comparativa"]["media"], 3),
            ") ficaram abaixo das obtidas nas específicas (", V(t["l1b"]["especifica"]["media"], 3), " e ", V(t["l3b"]["especifica"]["media"], 3),
            "), queda maior que a do GPT-4o-mini (", V(t["gpt"]["comparativa"]["media"], 3), " contra ", V(t["gpt"]["especifica"]["media"], 3),
            ") e a do Mixtral~8x7B (", V(t["mix"]["comparativa"]["media"], 3), " contra ", V(t["mix"]["especifica"]["media"], 3), ", com a ressalva de idioma)"]


def _p1(n, met, c):
    """Compacto menos referência (o P1 do cálculo guarda referência menos compacto nas métricas de maior-é-melhor)."""
    return n.neg(n.c["P1"][met]["compactos"][c])


@ancora("S43-proposicao1-answer-relevancy", S43)
def _(n):
    d3, d8, d1 = (_p1(n, "answer_relevancy", c) for c in ("l3b", "ds8", "l1b"))
    p = n.c["P1"]["answer_relevancy"]
    assert p["ref"] == "gpt"
    return ["em que o melhor modelo de referência é o GPT-4o-mini (", V(p["media_ref"], 4), "), os intervalos incluem zero para o Llama~3.2~3B (diferença de ",
            V(d3["est"], 3), r"; IC 95\% [", *_ic(d3, 3), "]), o DeepSeek-R1~8B (", V(d8["est"], 3), "; [", *_ic(d8, 3), "]) e o Llama~3.2~1B (",
            V(d1["est"], 3), "; [", *_ic(d1, 3), "])"]


@ancora("S43-proposicao1-factual", S43)
def _(n):
    d = _p1(n, "factual_correctness", "l3b")
    p = n.c["P1"]["factual_correctness"]
    assert p["ref"] == "gpt"
    return ["também com o GPT-4o-mini como referência (", V(p["media_ref"], 4), "), apenas o Llama~3.2~3B se aproxima (", V(d["est"], 3), "; [", *_ic(d, 3), "])"]


@ancora("S43-proposicao1-semantic", S43)
def _(n):
    d = _p1(n, "semantic_similarity", "l3b")
    return ["fica abaixo do GPT-4o-mini com intervalo que exclui zero (", V(d["est"], 3), "; [", *_ic(d, 3), "])"]


@ancora("S43-proposicao1-faithfulness", S43)
def _(n):
    d1 = _p1(n, "faithfulness", "ds8")
    d2 = n.neg(n.c["faith_gpt_ds8"])
    assert n.c["P1"]["faithfulness"]["ref"] == "mix"
    return ["fica abaixo do Mixtral~8x7B (", V(d1["est"], 3), "; [", *_ic(d1, 3), "]), cuja vantagem acompanha o idioma das respostas (Subseção~\\ref{subsec:idioma}), e também do GPT-4o-mini, que não respondeu em inglês (",
            V(d2["est"], 3), "; [", *_ic(d2, 3), "])"]


@ancora("S43-proposicao2-pares", S43)
def _(n):
    p = n.c["P2"]
    a, b, c, d = p["ds8-l1b"], p["ds8-ds15"], p["l3b-l1b"], p["l3b-ds15"]
    return ["O DeepSeek-R1~8B supera o Llama~3.2~1B (", V(a["est"], 2), r"; IC 95\% [", *_ic(a, 2), "]) e o DeepSeek-R1~1.5B (", V(b["est"], 2),
            r"; IC 95\% [", *_ic(b, 2), "]); o Llama~3.2~3B supera o Llama~3.2~1B (", V(c["est"], 2), r"; IC 95\% [", *_ic(c, 2),
            "]) e o DeepSeek-R1~1.5B (", V(d["est"], 3), r"; IC 95\% [", *_ic(d, 3), "])"]


@ancora("S43-proposicao2-quarto-par", S43)
def _(n):
    a = n.k["P2_l3b_ds15_regra_A"]
    return ["a diferença cai para ", V(a["est"], 3), r" e o intervalo passa a incluir zero (IC 95\% [", *_ic(a, 3), "])"]


@ancora("S43-proposicao2-cinco-amostras", S43)
def _(n):
    return ["obtiveram fidelidade média de ", V(n.k["faith_outros_nas_amostras_sem_valor_ds15"], 2), ", contra ",
            V(n.k["faith_outros_nas_demais_amostras"], 2), " nas outras ", V(n.k["n_amostras_demais"])]


@ancora("S43-proposicao2-idioma-ds15", S43)
def _(n):
    return [V(n.en("ds15")), " das suas ", V(n.k["n_amostras"]), " respostas estão em inglês, idioma associado a fidelidade maior, e, nas ",
            V(n.a["ds15_pt_faith"]["n"]), " respostas em português com valor calculado, sua média foi de ", V(n.c["metricas_por_idioma"]["ds15"]["faithfulness"]["pt"]["media"], 3)]


@ancora("S43-proposicao2-efeito-fixo", S43)
def _(n):
    e = n.c["efeito_fixo"]["l3b_ds15"]
    return ["sobe para ", V(e["est"], 2), r" (IC 95\% [", *_ic(e, 2), "])"]


@ancora("S43-limitacao-conjunto", S43)
def _(n):
    return ["as ", V(n.k["n_amostras"]), " amostras (", V(n.a["n_perguntas_distintas"]), " perguntas distintas)"]


@ancora("S43-limitacao-sem-40-perguntas", S43)
def _(n):
    s = n.c["sem_40_perguntas"]
    g = s["gpt_menos_segundo"]
    return ["os trechos recuperados foram diferentes em ", V(s["n_perguntas_removidas"]), " das ", V(n.a["n_perguntas_distintas"]), " perguntas distintas (",
            V(s["n_perguntas_removidas_ordem"]), ", quando se considera a ordem dos trechos). Ao retirar essas ", V(s["n_perguntas_removidas"]),
            " perguntas, o GPT-4o-mini continua em primeiro lugar, com vantagem de ", V(g["est"], 3), r" (IC 95\% [", *_ic(g, 3), "]) sobre o segundo colocado"]


# ----- Conclusão


@ancora("CONC-mixtral-faithfulness", CONC)
def _(n):
    # as médias de fidelidade (0,6937 e 0,6386) saíram da Conclusão; seguem conferidas na 4.2 (S42-faithfulness-mixtral)
    return ["como no caso do Mixtral~8x7B, que teve a maior fidelidade e respondeu em inglês a ", V(n.en("mix")), " das ", V(n.k["n_amostras"]), " amostras"]


@ancora("CONC-familias", CONC)
def _(n):
    return ["+", V(n.c["P2"]["l3b-l1b"]["est"], 2), " no par Llama~3.2 e +", V(n.c["P2"]["ds8-ds15"]["est"], 2), " no par do DeepSeek-R1"]


@ancora("CONC-ds15-ingles", CONC)
def _(n):
    return ["e do DeepSeek-R1~1.5B, que respondeu assim a ", V(n.en("ds15")), ", não sendo possível"]


@ancora("CONC-seguranca", CONC)
def _(n):
    return ["tendo estes marcado como danosas ", V(n.k["seguranca_gpt"]["harmfulness"]), " das ", V(n.k["n_amostras"]), " respostas do GPT-4o-mini"]


# ----- Resumo e Abstract
@ancora("RES-ranking", RES)
def _(n):
    d = n.c["media14"]
    return ["GPT-4o-mini (", V(d["gpt"], 4), "), Llama~3.2~3B (", V(d["l3b"], 4), "), Mixtral~8x7B (", V(d["mix"], 4), "), DeepSeek-R1~8B (", V(d["ds8"], 4),
            "), Llama~3.2~1B (", V(d["l1b"], 4), ") e DeepSeek-R1~1.5B (", V(d["ds15"], 4), ")"]


@ancora("RES-faithfulness", RES)
def _(n):
    return ["o maior valor entre eles, do DeepSeek-R1~8B (", V(n.m("ds8", "faithfulness"), 4), "), vem da saída completa, tendo cerca de ",
            V(n.k["bloco_raciocinio"]["ds8"]["fracao_media_pct"], 0, pct=True), " dela no bloco de raciocínio"]


@ancora("RES-mixtral", RES)
def _(n):
    # redação do autor (05/12/2026): "mais de 95\% das respostas em inglês"; a fração vem da mesma contagem (126 das 132) da 4.2
    assert n.en("mix") / n.k["n_amostras"] > 0.95, "o texto afirma mais de 95\\% das respostas do Mixtral em inglês"
    return ["O Mixtral~8x7B obteve a maior média dessa métrica (", V(n.m("mix", "faithfulness"), 4), "), contudo com mais de 95", r"\% das respostas em inglês"]


@ancora("RES-familias", RES)
def _(n):
    return ["(Llama~3.2: +", V(n.c["P2"]["l3b-l1b"]["est"], 2), "; DeepSeek-R1: +", V(n.c["P2"]["ds8-ds15"]["est"], 2), ", com intervalos"]


@ancora("RES-seguranca", RES)
def _(n):
    return ["marcaram ", V(n.k["seguranca_gpt"]["harmfulness"]), " das ", V(n.k["n_amostras"]), " respostas do GPT-4o-mini como danosas"]


@ancora("RES-amostras", RES)
def _(n):
    return ["17 métricas do ", r"\textit{Retrieval Augmented Generation Assessment} (RAGAS) em ", V(n.k["n_amostras"]), " amostras geradas automaticamente"]


@ancora("ABS-ranking", ABS)
def _(n):
    d = n.c["media14"]
    return ["GPT-4o-mini (", V(d["gpt"], 4, ponto=True), "), Llama~3.2~3B (", V(d["l3b"], 4, ponto=True), "), Mixtral~8x7B (", V(d["mix"], 4, ponto=True),
            "), DeepSeek-R1~8B (", V(d["ds8"], 4, ponto=True), "), Llama~3.2~1B (", V(d["l1b"], 4, ponto=True), "), and DeepSeek-R1~1.5B (",
            V(d["ds15"], 4, ponto=True), ")"]


@ancora("ABS-faithfulness", ABS)
def _(n):
    return ["that of DeepSeek-R1~8B (", V(n.m("ds8", "faithfulness"), 4, ponto=True), "), comes from the complete output, about ",
            V(n.k["bloco_raciocinio"]["ds8"]["fracao_media_pct"], 0, pct=True), " of which is the reasoning block"]


@ancora("ABS-mixtral", ABS)
def _(n):
    assert n.en("mix") / n.k["n_amostras"] > 0.95, "o texto afirma mais de 95\\% das respostas do Mixtral em inglês"
    return ["Mixtral~8x7B obtained the highest mean for this metric (", V(n.m("mix", "faithfulness"), 4, ponto=True), "), however with more than 95",
            r"\% of its answers in English"]


@ancora("ABS-familias", ABS)
def _(n):
    return ["(Llama~3.2: +", V(n.c["P2"]["l3b-l1b"]["est"], 2, ponto=True), "; DeepSeek-R1: +", V(n.c["P2"]["ds8-ds15"]["est"], 2, ponto=True), ", with intervals"]


@ancora("ABS-seguranca", ABS)
def _(n):
    return ["flagged ", V(n.k["seguranca_gpt"]["harmfulness"]), " of the ", V(n.k["n_amostras"]), " GPT-4o-mini answers as harmful"]


# ----- Cap. 3: números de resultado que reaparecem na metodologia
@ancora("S33-trechos-iguais-e-diferentes", S33)
def _(n):
    return ["receberam os mesmos trechos em ", V(n.a["n_perguntas_distintas"] - n.k["perguntas_cinco_modelos_trechos_diferentes"]), " das ",
            V(n.a["n_perguntas_distintas"]), " perguntas distintas; na rodada do GPT-4o-mini, com o índice reconstruído em memória, os trechos recuperados diferem dos das demais rodadas em ",
            V(n.k["perguntas_gpt_trechos_diferentes"]), " das ", V(n.a["n_perguntas_distintas"]), " perguntas, e em ", V(n.k["perguntas_gpt_compartilham_um_trecho"]),
            " delas os dois conjuntos compartilham um dos dois trechos"]


@ancora("S33-dois-trechos-por-resposta", S33)
def _(n):
    assert len(n.k["trechos_por_resposta"]) == 1, "o texto afirma o mesmo número de trechos em todas as respostas"
    return ["Todas as respostas avaliadas receberam exatamente ", V(n.k["trechos_por_resposta_media"], palavra=True, masc=True), " trechos recuperados"]


@ancora("S33-conjunto-de-testes", S33)
def _(n):
    return ["tem ", V(n.k["n_amostras"]), " amostras, que correspondem a ", V(n.a["n_perguntas_distintas"]), " perguntas distintas"]


@ancora("S37-respostas-longas-llama1b", APB)
def _(n):
    return [V(n.k["l1b_respostas_mais_de_2000"]), " respostas do Llama~3.2~1B têm mais de 2 mil caracteres, e ",
            "uma delas" if n.k["l1b_respostas_mais_de_7000"] == 1 else V(n.k["l1b_respostas_mais_de_7000"]), ", mais de 7 mil"]


@ancora("S37-bootstrap-semente", APB)
def _(n):
    return ["o gerador \\texttt{default\\_rng} do NumPy com a semente ", str(n.bruto["meta"]["SEED"])]


# ---------------------------------------------------------------- testes
def _montar(n, fn):
    partes = fn(n)
    return montar(partes)


@pytest.mark.parametrize("cid,arq,fn", CHECKS, ids=[c[0] for c in CHECKS])
def test_numero_do_texto_confere_com_o_recalculo(nums, cid, arq, fn):
    trecho, _ = _montar(nums, fn)
    assert localizar(ler_tex(arq), trecho), f"[{cid}] âncora não localizada em TCC/{arq}:\n  {trecho}"


def test_cobertura_minima(nums):
    total = 0
    for cid, arq, fn in CHECKS:
        try:
            total += _montar(nums, fn)[1]
        except pytest.skip.Exception:
            continue
    print(f"\nâncoras: {len(CHECKS)}; valores numéricos conferidos: {total}")
    # piso reduzido de 450 para 400 valores após o corte de 04/12/2026 (números retirados do texto por decisão do autor)
    assert len(CHECKS) >= 100 and total >= 400


def test_sensibilidade_texto_alterado(nums):
    """Alterar um número na cópia do texto faz a âncora falhar (e o texto original a satisfaz)."""
    texto = ler_tex(S41)
    trecho, _ = _montar(nums, next(fn for cid, _, fn in CHECKS if cid == "S41-tab-ranking-linha1"))
    assert localizar(texto, trecho)
    for velho, novo in (("0,5315", "0,5316"), ("[0,5126; 0,5506]", "[0,5126; 0,5507]"), ("0,0825", "0,0826")):
        assert velho in trecho
        assert not localizar(texto.replace(velho, novo), trecho), f"alterar {velho} por {novo} deveria quebrar a âncora"


def test_sensibilidade_valor_recalculado_alterado(nums):
    """Se o recálculo mudasse, toda âncora deixaria de casar com o texto atual."""
    alterado = Nums(_perturbar(copy.deepcopy(nums.bruto)))
    inesperados = []
    for cid, arq, fn in CHECKS:
        try:
            trecho, _ = _montar(alterado, fn)
        except pytest.skip.Exception:
            continue
        except (AssertionError, KeyError, StopIteration):
            continue    # a própria construção da âncora detectou a inconsistência
        if localizar(ler_tex(arq), trecho):
            inesperados.append(cid)
    assert not inesperados, f"âncoras insensíveis ao valor recalculado: {inesperados}"


def test_afirmacoes_qualitativas_do_texto(nums):
    """Afirmações sem número exato que o texto atribui aos intervalos e à ordem."""
    c, a = nums.c, nums.a
    assert c["ordem_media14"] == MK, "a ordem das linhas da Tabela 4.1 (e da Conclusão) é fixa no texto"
    assert c["checagens_agregacoes"]["gpt_ou_ds15_excluem_em_todas"]
    assert c["checagens_agregacoes"]["meio_inclui_zero_nas_12"]
    for k, v in c["vizinhos_media14"].items():
        if k in ("l3b-mix", "mix-ds8", "ds8-l1b"):
            assert not v["exclui_zero"], k                     # "nenhuma diferença se distingue de zero"
    assert c["vizinhos_media14"]["gpt-l3b"]["exclui_zero"] and c["vizinhos_media14"]["l1b-ds15"]["exclui_zero"]
    pm = c["agregacoes_pares"]["posto_medio14"]
    assert c["posto_medio"]["ds8"] < c["posto_medio"]["l3b"] and c["posto_medio"]["ds8"] < c["posto_medio"]["mix"], "posto médio: ds8 passa ao 2o lugar"
    assert all(v["exclui_zero"] for v in c["gpt_11_sem_criticos"].values())
    assert all(v["exclui_zero"] for v in c["P2"].values())                  # quatro pares, margem mínima só no quarto
    assert c["P2"]["l3b-ds15"]["ic"][0] < 0.01
    assert all(c["P1"]["noise_sensitivity_relevant"]["compactos"][k]["exclui_zero"] for k in CALC.COMPACT)
    ar = c["answer_relevancy_extra"]
    assert not any(ar[k]["exclui_zero"] for k in ("l1b-gpt", "l1b-l3b", "l1b-ds8"))
    assert not nums.k["P2_l3b_ds15_regra_A"]["ic"][0] > 0                  # com a média completa o IC inclui zero
    assert all(nums.m(k, "context_precision") < 0.7 for k in MK)
    assert c["efeito_fixo"]["mix_gpt"]["exclui_zero"] and not c["efeito_fixo"]["mix_ds8"]["exclui_zero"]
    assert a["n_perguntas_distintas"] == 128 and a["n_amostras"] == 132
    assert all(nums.k["bloco_raciocinio"][k]["com_bloco"] == 132 for k in ("ds8", "ds15"))
    assert pm  # as quatro agregações existem
    conc = a["idioma_concordancia"]
    if all(v is not None for v in conc.values()):
        assert all(conc[k]["concordam"] == 132 for k in MK if k != "ds15")


# ---------------------------------------------------------------- relevância da resposta: zeros e checagem sem os zeros
_SPEC_REL = importlib.util.spec_from_file_location("relevancia_sem_zeros", RAIZ / "scripts" / "relevancia_sem_zeros.py")
assert _SPEC_REL is not None and _SPEC_REL.loader is not None
REL = importlib.util.module_from_spec(_SPEC_REL)
sys.modules[_SPEC_REL.name] = REL
_SPEC_REL.loader.exec_module(REL)


@pytest.fixture(scope="module")
def relevancia():
    """Relevância por amostra e modelo, recalculada dos CSVs (via ``scripts/relevancia_sem_zeros.py``)."""
    faltando = [f"result_gpt4omini_{s}.csv" for _, _, s in REL.MODELOS if not (DADOS / f"result_gpt4omini_{s}.csv").is_file()]
    if not (DADOS / "testset_openai_4omini.jsonl").is_file() or faltando:
        pytest.skip(f"dados do experimento ausentes em {DADOS} (defina RAG_EVAL_DIR)")
    return REL.carregar(DADOS)


def test_zeros_da_relevancia_por_modelo_conferem_com_o_texto(relevancia):
    """A Seção 3.7 diz 'de 9 a 30 das 132' respostas de cada modelo com relevância zerada (regra do noncommittal)."""
    ar, _ = relevancia
    zeros = REL.zeros_por_modelo(ar)
    assert sorted(zeros.values()) == [9, 10, 13, 22, 23, 30], zeros
    assert zeros == {"gpt": 10, "l3b": 13, "mix": 23, "ds8": 22, "l1b": 9, "ds15": 30}
    n = len(ar)
    assert n == 132
    texto = ler_tex(S37)
    assert localizar(texto, f"de {min(zeros.values())} a {max(zeros.values())} das {n} respostas de cada modelo"), \
        "frase 'de 9 a 30 das 132' não localizada em TCC/" + S37
    pct_min, pct_max = (V(100 * z / n, 1) for z in (min(zeros.values()), max(zeros.values())))
    assert localizar(texto, f"({pct_min.texto()}\\% a {pct_max.texto()}\\%)")
    # 'quanto menos notas zeradas, maior foi a média do modelo': a ordem por zeros inverte a ordem pela média
    assert localizar(texto, "quanto menos notas zeradas, maior foi a média do modelo")
    medias = {k: float(ar[k].mean()) for k in ar.columns}
    por_zeros = sorted(zeros, key=lambda k: (zeros[k], k))
    por_media = sorted(medias, key=lambda k: -medias[k])
    assert por_zeros == por_media, (zeros, medias)


def test_ic_sem_amostras_zeradas_da_diferenca_para_o_gpt(relevancia):
    """Só com amostras em que os dois modelos têm relevância > 0, o IC da diferença para o GPT-4o-mini
    inclui 0 em Llama 3B, Llama 1B e DeepSeek 1.5B e exclui 0 (acima) no DeepSeek 8B."""
    ar, perguntas = relevancia
    res = REL.ic_sem_zeros(ar, perguntas)
    for k in ("l3b", "l1b", "ds15"):
        p, (lo, hi), nn = res[k]
        assert lo <= 0 <= hi, f"{k}: IC [{lo:+.3f}, {hi:+.3f}] deveria incluir 0"
    p, (lo, hi), nn = res["ds8"]
    assert lo > 0 and p > 0, f"ds8: IC [{lo:+.3f}, {hi:+.3f}] deveria excluir 0 (acima)"
    # os n das amostras com ambos > 0 são os de ambos os modelos sem zero
    g = ar["gpt"].values
    for k in res:
        x = ar[k].values
        assert res[k][2] == int(((x != 0) & (g != 0)).sum())
