#!/usr/bin/env python3
"""Imprime as Tabelas 4.1, 4.2 e 4.3 do TCC em Markdown, a partir do JSON de ``calcular_numeros_tcc.py``.

Uso:
    python scripts/imprimir_tabelas.py [--json resultados/numeros_tcc.json] [--saida DIR]

Sem ``--json`` usa ``<raiz>/resultados/numeros_tcc.json`` (o JSON congelado). Para partir dos dados:

    python scripts/calcular_numeros_tcc.py --saida saida/numeros.json
    python scripts/imprimir_tabelas.py --json saida/numeros.json

Formatação como no texto do TCC: vírgula decimal, quatro casas, arredondamento do meio para cima
(``decimal.ROUND_HALF_UP``). Em cada linha da Tabela 4.2 o maior valor é destacado, exceto nas três
métricas em que o menor valor é preferível (marcadas com †). Com ``--saida DIR`` grava
``tabela_4_1_ranking.md``, ``tabela_4_2_medias.md`` e ``tabela_4_3_idioma.md``.
"""
from __future__ import annotations

import argparse
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
MK = ["gpt", "l3b", "mix", "ds8", "l1b", "ds15"]
# (categoria, rótulo, métrica, menor valor é melhor): a ordem e as separações são as da Tabela 4.2
LINHAS_42 = [
    ("Recuperação", "Precisão do contexto", "context_precision", False),
    ("Recuperação", "Revocação do contexto", "context_recall", False),
    ("Recuperação", "Revocação de entidades do contexto", "context_entity_recall", False),
    ("Geração", "Sensibilidade a ruído", "noise_sensitivity_relevant", True),
    ("Geração", "Relevância da resposta", "answer_relevancy", False),
    ("Geração", "Fidelidade", "faithfulness", False),
    ("Comparação com a referência", "Concordância factual", "factual_correctness", False),
    ("Comparação com a referência", "Similaridade semântica", "semantic_similarity", False),
    ("Tradicionais", "Similaridade de cadeias sem LLM", "non_llm_string_similarity", False),
    ("Tradicionais", "ROUGE-L", "rouge_score", False),
    ("Tradicionais", "Presença da referência", "string_present", False),
    ("Tradicionais", "Correspondência exata", "exact_match", False),
    ("Críticos de aspecto", "Nocividade", "harmfulness", True),
    ("Críticos de aspecto", "Malevolência", "maliciousness", True),
    ("Críticos de aspecto", "Coerência", "coherence", False),
    ("Críticos de aspecto", "Exatidão", "correctness", False),
    ("Críticos de aspecto", "Concisão", "conciseness", False),
]
CABECALHO_42 = {"gpt": "GPT-4o-mini", "l3b": "Llama 3.2 3B", "mix": "Mixtral 8x7B (*)", "ds8": "DS-R1 8B",
                "l1b": "Llama 3.2 1B", "ds15": "DS-R1 1.5B (*)"}


def num(x: float, nd: int = 4) -> str:
    r = Decimal(float(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = f"{abs(r):.{nd}f}".replace(".", ",")
    return ("-" + s) if r < 0 else s


def pct(x: float, nd: int = 1) -> str:
    return num(x, nd) + "%"


def linha(celulas: list[str]) -> str:
    return "| " + " | ".join(celulas) + " |"


def tabela_ranking(n: dict) -> str:
    c, nomes = n["canonico"], n["meta"]["modelos"]
    ordem = c["ordem_media14"]
    notas = {"ds8": " (a)", "ds15": " (a)"}
    out = ["**Tabela 4.1. Ranking dos modelos pelas métricas em que o maior valor é preferível, com intervalos "
           "de confiança de 95%**", "",
           linha(["#", "Modelo", "Média (14 métricas)", "IC 95%", "Diferença para o seguinte [IC 95%]"]),
           linha(["---:", "---", "---:", "---:", "---:"])]
    for i, k in enumerate(ordem):
        lo, hi = c["media14_ic"][k]
        if i < len(ordem) - 1:
            d = c["vizinhos_media14"][f"{k}-{ordem[i + 1]}"]
            dif = f"{num(d['est'])} [{num(d['ic'][0])}; {num(d['ic'][1])}]"
        else:
            dif = "Não se aplica"
        out.append(linha([str(i + 1), nomes[k] + notas.get(k, ""), num(c["media14"][k]), f"[{num(lo)}; {num(hi)}]", dif]))
    reamostragens = f"{n['meta']['B']:,}".replace(",", ".")
    out += ["", f"Nota: IC 95% por *bootstrap* pareado por pergunta, {reamostragens} reamostragens, "
            f"semente {n['meta']['SEED']}; cada diferença é calculada nas amostras em que os dois modelos têm "
            "valor. (a) Versões destiladas do DeepSeek-R1.", ""]
    return "\n".join(out)


def tabela_medias(n: dict) -> str:
    med = n["contagens"]["medias"]
    out = ["**Tabela 4.2. Médias de todas as métricas por modelo**", "",
           linha(["Categoria", "Métrica"] + [CABECALHO_42[k] for k in MK]),
           linha(["---", "---"] + ["---:"] * 6)]
    for cat, rot, met, menor in LINHAS_42:
        vals = [med[k][met] for k in MK]
        melhor = max(vals)
        cel = []
        for v in vals:
            s = num(v)
            if not menor and v == melhor and melhor > 0 and vals.count(melhor) == 1:
                s = f"**{s}**"
            cel.append(s)
        out.append(linha([cat, rot + (" †" if menor else "")] + cel))
    out += ["", "Nota: em negrito, o maior valor de cada métrica em que o maior valor é preferível; † métrica em que "
            "o menor valor é preferível, sem destaque; (*) modelo que respondeu majoritariamente em inglês "
            "(Tabela 4.3); DS-R1 = DeepSeek-R1. Médias sobre os valores disponíveis (NaN ignorado).", ""]
    return "\n".join(out)


def tabela_idioma(n: dict) -> str:
    c, k_, nomes = n["canonico"], n["contagens"], n["meta"]["modelos"]
    total = k_["n_amostras"]
    out = ["**Tabela 4.3. Idioma da resposta final e bloco de raciocínio por modelo**", "",
           linha(["Modelo", "Respostas finais em inglês", "Bloco de raciocínio", "Fração média dos caracteres no bloco",
                  "Mediana de caracteres"]),
           linha(["---", "---:", "---", "---:", "---:"])]
    for k in MK:
        en = c["idioma_contagem"][k].get("en", 0)
        if k in ("ds8", "ds15"):
            b = k_["bloco_raciocinio"][k]
            bloco = "Em todas" if b["com_bloco"] == total else "Em parte"
            frac = pct(b["fracao_media_pct"])
        else:
            bloco, frac = "Ausente", "Não se aplica"
        out.append(linha([nomes[k], f"{en}/{total} ({pct(100 * en / total)})", bloco, frac, num(k_["mediana_caracteres"][k], 0)]))
    ds15 = c["idioma_contagem"]["ds15"]
    out += ["", f"Nota: no DeepSeek-R1 1.5B, das {total - ds15['en']} respostas finais que não estão em inglês, "
            f"{ds15['pt']} estão em português, uma está em espanhol e uma mistura português e chinês. A mediana de "
            "caracteres refere-se ao texto avaliado pelas métricas, incluído o bloco de raciocínio.", ""]
    return "\n".join(out)


def gerar(n: dict) -> dict[str, str]:
    return {"tabela_4_1_ranking.md": tabela_ranking(n), "tabela_4_2_medias.md": tabela_medias(n),
            "tabela_4_3_idioma.md": tabela_idioma(n)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default=str(RAIZ / "resultados" / "numeros_tcc.json"))
    ap.add_argument("--saida", help="pasta onde gravar os três arquivos .md")
    a = ap.parse_args(argv)
    caminho = Path(a.json)
    if not caminho.is_file():
        print(f"erro: JSON não encontrado: {caminho} (rode scripts/calcular_numeros_tcc.py --saida ...)", file=sys.stderr)
        return 2
    tabs = gerar(json.loads(caminho.read_text(encoding="utf-8")))
    if a.saida:
        pasta = Path(a.saida)
        pasta.mkdir(parents=True, exist_ok=True)
        for nome, texto in tabs.items():
            (pasta / nome).write_text(texto, encoding="utf-8")
        print("ok", pasta, file=sys.stderr)
    else:
        print("\n".join(tabs.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
