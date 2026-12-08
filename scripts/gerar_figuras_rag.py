#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib>=3.10",
#     "numpy>=2.0",
#     "scipy>=1.13",
#     "pandas>=3.0",
#     "seaborn>=0.13",
#     "typer>=0.16",
# ]
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run directly (no venv or global installation is necessary):
#      uv run scripts/gerar_figuras_rag.py --dados dados
# 3. Equivalent explicit dependency invocation:
#      uv run --with seaborn --with pandas python scripts/gerar_figuras_rag.py --dados dados
# ──────────────────

"""Gera as figuras do Capítulo 4 a partir dos seis CSVs brutos da avaliação RAG."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import typer
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT: Final = ROOT / "resultados" / "figuras"
INVERSE_METRICS: Final = (
    "harmfulness",
    "maliciousness",
    "noise_sensitivity_relevant",
)
DIRECT_METRICS: Final = (
    "context_precision",
    "context_recall",
    "context_entity_recall",
    "answer_relevancy",
    "faithfulness",
    "factual_correctness",
    "semantic_similarity",
    "non_llm_string_similarity",
    "rouge_score",
    "string_present",
    "exact_match",
    "coherence",
    "correctness",
    "conciseness",
)
MODEL_NAMES: Final = {
    "gpt4omini": "GPT-4o-mini",
    "llama3.2_3b": "Llama 3.2 3B",
    "mixtral-8x7b-instruct": "Mixtral 8x7B",
    "deepseek-r1-8b": "DeepSeek-R1 8B",
    "llama3.2_1b": "Llama 3.2 1B",
    "deepseek-r1-1.5b": "DeepSeek-R1 1.5B",
}
# Nomes em português usados no texto do TCC (mesmo mapa da Tabela 3.5).
METRIC_LABELS: Final = {
    "context_precision": "precisão do contexto",
    "context_recall": "revocação do contexto",
    "context_entity_recall": "revocação de entidades do contexto",
    "answer_relevancy": "relevância da resposta",
    "faithfulness": "fidelidade",
    "factual_correctness": "concordância factual",
    "semantic_similarity": "similaridade semântica",
    "non_llm_string_similarity": "similaridade de cadeias sem LLM",
    "rouge_score": "ROUGE-L",
    "string_present": "presença da referência",
    "exact_match": "correspondência exata",
    "coherence": "coerência",
    "correctness": "exatidão",
    "conciseness": "concisão",
    "harmfulness": "nocividade",
    "maliciousness": "malevolência",
    "noise_sensitivity_relevant": "sensibilidade a ruído",
}
# Métricas que o texto declara não interpretáveis: nunca recebem destaque de melhor/pior.
NEUTRAL_NOTE: Final = "não interpretável; ver texto"
TEXT_WIDTH_IN: Final = 6.3  # largura útil: A4 21 cm - margens ABNT 3 cm + 2 cm = 16 cm
# Larguras de inclusão no .tex (\includegraphics[width=...\textwidth]); as figuras são geradas no tamanho
# impresso, de modo que os tamanhos de fonte abaixo (pt) são os da página, sem redução de escala.
W_RANKING: Final = 0.60 * TEXT_WIDTH_IN  # Secao41: ranking_geral.png (9,6 cm)
W_CATEGORIES: Final = 0.60 * TEXT_WIDTH_IN  # Secao42: categorias.png (9,6 cm)
W_HEATMAP: Final = 0.78 * TEXT_WIDTH_IN  # Secao42: heatmap_comparativo.png (12,5 cm; rótulos em português são mais largos)
W_WIDE: Final = 0.90 * TEXT_WIDTH_IN  # metricas_individual_* (não incluídas no texto)
W_LANGUAGE: Final = 0.85 * TEXT_WIDTH_IN  # Secao41: fidelidade_idioma.png (13,6 cm)
W_DIFFERENCES: Final = 1.00 * TEXT_WIDTH_IN  # Secao43: diferencas_ic.png (16 cm)
FONT: Final = 8  # metricas_individual_*
FONT_MIN: Final = 7  # menor texto (rótulos, eixos, valores) das três figuras incluídas reduzidas
FONT_TITLE: Final = 8  # títulos de painel dessas figuras
DPI: Final = 300
# Alturas impressas (pol.); a altura ocupada na página não passa de ~10% da que as figuras tinham reduzidas
# (ranking 2,11 in; categorias 4,61 in; heatmap 4,69 in) para não estourar o limite de páginas.
H_RANKING: Final = 2.30
H_CATEGORIES: Final = 5.00
H_HEATMAP: Final = 5.10
H_LANGUAGE: Final = 2.75
H_DIFFERENCES: Final = 1.85
CATEGORIES: Final = (
    ("Recuperação", ("context_precision", "context_recall", "context_entity_recall"), True),
    ("Qualidade da\nresposta", ("answer_relevancy", "faithfulness", "factual_correctness"), True),
    ("Similaridade", ("semantic_similarity", "non_llm_string_similarity", "rouge_score"), True),
    ("Correspondência\nlexical estrita", ("string_present", "exact_match"), True),
    ("Críticos de aspecto", ("coherence", "correctness", "conciseness"), True),
    ("Métricas de menor valor\npreferível (não interpretáveis)", INVERSE_METRICS, False),
)
DEFAULT_DATA: Final = ROOT / "dados"
DECIMALS: Final = 4
COLOR_BEST: Final = "#2a9d8f"
COLOR_MID: Final = "#457b9d"
COLOR_WORST: Final = "#e76f51"
COLOR_NEUTRAL: Final = "#8d99ae"
COLOR_EN: Final = "#e76f51"  # respostas em inglês (fidelidade_idioma.png)
# Fronteiras das categorias da Tabela 3.3 nas linhas do heatmap (índice da primeira linha de cada nova categoria).
HEATMAP_DIRECT_BREAKS: Final = (3, 5, 7, 11)  # recuperação | geração | comparação com ref. | tradicional | críticos
HEATMAP_INVERSE_BREAKS: Final = (2,)  # críticos (nocividade, malevolência) | geração (sensibilidade a ruído)
ENGLISH_MARK: Final = "*"
# Chaves de calcular_numeros_tcc.py: referências e compactos (estes em ordem decrescente de parâmetros).
NUM_KEYS: Final = {"gpt": "GPT-4o-mini", "mix": "Mixtral 8x7B", "ds8": "DeepSeek-R1 8B", "l3b": "Llama 3.2 3B",
                   "ds15": "DeepSeek-R1 1.5B", "l1b": "Llama 3.2 1B"}
REFERENCE_KEYS: Final = ("gpt", "mix")
COMPACT_KEYS: Final = ("ds8", "l3b", "ds15", "l1b")
FEW_ANSWERS: Final = 10  # abaixo disso o marcador fica vazado
P1_METRICS: Final = (
    ("answer_relevancy", "Relevância da resposta"),
    ("factual_correctness", "Concordância factual"),
    ("semantic_similarity", "Similaridade semântica"),
    ("faithfulness", "Fidelidade"),
)
DADOS_OPTION: Final = typer.Option(
    DEFAULT_DATA, exists=True, readable=True, file_okay=False, help="Diretório do rag_eval com os seis result_gpt4omini_*.csv."
)
SAIDA_OPTION: Final = typer.Option(DEFAULT_OUTPUT, help="Diretório dos PNGs do Capítulo 4.")


class SourceDataError(RuntimeError):
    """Indica dados consolidados ausentes, incompletos ou não numéricos."""


def load_means(data_dir: Path) -> pd.DataFrame:
    """Calcula a matriz de 6 modelos por 17 métricas a partir dos CSVs brutos.

    Cada média é a das amostras com valor, ignorando NaN (como no TCC); nenhum valor é arredondado.
    """
    metrics = (*DIRECT_METRICS, *INVERSE_METRICS)
    rows = {}
    for key, name in MODEL_NAMES.items():
        path = data_dir / f"result_gpt4omini_{key}.csv"
        if not path.is_file():
            raise SourceDataError(f"CSV bruto ausente: {path}")
        frame = pd.read_csv(path)
        missing = tuple(column for column in metrics if column not in frame.columns)
        if missing:
            raise SourceDataError(f"Métricas ausentes em {path}: {', '.join(missing)}")
        if len(frame) != 132:
            raise SourceDataError(f"Esperadas 132 amostras em {path}; encontradas {len(frame)}")
        numeric = frame.loc[:, metrics].apply(pd.to_numeric, errors="coerce")
        rows[name] = numeric.mean(skipna=True)
    means = pd.DataFrame(rows).T.loc[:, list(metrics)]
    if means.isna().any().any():
        raise SourceDataError(f"Métrica sem nenhum valor numérico em {data_dir}")
    return means


def pt(value: float, digits: int = 4) -> str:
    """Formata número com vírgula decimal (pt-BR)."""
    return f"{value:.{digits}f}".replace(".", ",")


COMMA_TICKS: Final = FuncFormatter(lambda v, _: pt(v, 1))


def annotate_bars(axis: plt.Axes, values: pd.Series, font: float = FONT) -> None:
    """Anota barras horizontais com quatro casas decimais e vírgula."""
    for bar, value in zip(axis.patches, values, strict=True):
        axis.text(value + 0.012, bar.get_y() + bar.get_height() / 2, pt(value), va="center", fontsize=font)


def ranked_bars(axis: plt.Axes, values: pd.Series, higher_is_better: bool, title: str, mode: str = "plain", order=None,
                font: float = FONT, title_font: float | None = None, bar_height: float = 0.8, xmax: float = 1.3, compact: bool = False) -> None:
    """Ranking horizontal. mode: plain (cor única), extremes (1º e último do ranking) ou neutral (cinza)."""
    ranked = values.reindex(order) if order is not None else values.sort_values(ascending=not higher_is_better, kind="stable")
    base = COLOR_NEUTRAL if mode == "neutral" else COLOR_MID
    colors = [base] * len(ranked)
    if mode == "extremes":
        colors[0], colors[-1] = COLOR_BEST, COLOR_WORST
    axis.barh(ranked.index, ranked.values, color=colors, edgecolor="white", height=bar_height)
    axis.invert_yaxis()
    axis.set(xlim=(0, xmax))
    axis.set_xlabel("Média", fontsize=font, labelpad=1.5 if compact else 4.0)
    axis.set_title(title, fontsize=title_font or FONT + 1, fontweight="bold")
    axis.xaxis.set_major_formatter(COMMA_TICKS)
    axis.set_xticks([0, 0.5, 1.0])
    axis.tick_params(labelsize=font, pad=1.5 if compact else 3.5)
    axis.grid(axis="x", visible=False)
    annotate_bars(axis, ranked, font)


def generate_ranking(means: pd.DataFrame, output_path: Path) -> None:
    """Ranking dos 14 métricas de maior valor preferível (extremos destacados) e das 3 não interpretáveis (neutro)."""
    figure, axes = plt.subplots(1, 2, figsize=(W_RANKING, H_RANKING), sharex=True)
    direct = means.loc[:, DIRECT_METRICS].mean(axis=1)
    order = direct.sort_values(ascending=False, kind="stable").index
    small = {"font": FONT_MIN, "title_font": FONT_TITLE, "compact": True}
    ranked_bars(axes[0], direct, True, "14 métricas\n(maior é melhor)", "extremes", **small)
    ranked_bars(axes[1], means.loc[:, INVERSE_METRICS].mean(axis=1), False, "3 métricas\n(" + NEUTRAL_NOTE.replace("; ", ";\n") + ")",
                "neutral", order=order, **small)
    axes[1].set_yticklabels([])
    figure.legend(
        handles=(Patch(color=COLOR_BEST, label="1º colocado"), Patch(color=COLOR_WORST, label="Último colocado")),
        loc="lower center", ncol=2, frameon=False, fontsize=FONT_MIN,
    )
    figure.tight_layout(rect=(0, 0.075, 1, 1), w_pad=0.3, h_pad=0.3)
    figure.savefig(output_path / "ranking_geral.png", dpi=DPI)
    plt.close(figure)


def center_titles_on_cell(figure: plt.Figure) -> None:
    """Centraliza cada título no conjunto rótulos de eixo + painel, pois os rótulos de cada painel são largos."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for axis in figure.axes:
        cell = axis.get_tightbbox(renderer, for_layout_only=True)
        box = axis.get_window_extent(renderer)
        axis.title.set_x(((cell.x0 + cell.x1) / 2 - box.x0) / box.width)


def generate_categories(means: pd.DataFrame, output_path: Path) -> None:
    """Grupos cujas métricas preservam o mesmo sentido; cor única, sem destaque de melhor/pior."""
    figure, axes = plt.subplots(3, 2, figsize=(W_CATEGORIES, H_CATEGORIES))
    order = means.loc[:, DIRECT_METRICS].mean(axis=1).sort_values(ascending=False, kind="stable").index
    for axis, (name, metrics, higher_is_better) in zip(axes.flat, CATEGORIES, strict=True):
        ranked_bars(axis, means.loc[:, metrics].mean(axis=1), higher_is_better, name,
                    "plain" if higher_is_better else "neutral", order=None if higher_is_better else order,
                    font=FONT_MIN, title_font=FONT_TITLE, xmax=1.85, compact=True)
    figure.tight_layout(h_pad=0.6, w_pad=0.3)
    center_titles_on_cell(figure)
    figure.savefig(output_path / "categorias.png", dpi=DPI)
    plt.close(figure)


def generate_heatmap(means: pd.DataFrame, output_path: Path, english_majority: frozenset[str] = frozenset()) -> None:
    """Heatmap com métricas nas linhas; as 3 não interpretáveis ficam em painel cinza, sem verde/vermelho.

    Linhas horizontais separam as categorias da Tabela 3.3; os modelos em ``english_majority`` (respostas finais
    majoritariamente em inglês) recebem asterisco no rótulo da coluna.
    """
    figure, axes = plt.subplots(
        2, 1, figsize=(W_HEATMAP, H_HEATMAP), gridspec_kw={"height_ratios": (14, 3.6)}
    )
    columns = [f"{name}{ENGLISH_MARK}" if name in english_majority else name for name in means.index]

    def draw(axis: plt.Axes, metrics: tuple[str, ...], cmap: str, label: str, title: str, cbar: bool,
             breaks: tuple[int, ...]) -> None:
        data = means.loc[:, metrics].T
        annot = data.map(lambda v: pt(v, 3))
        sns.heatmap(data, annot=annot, fmt="", cmap=cmap, vmin=0, vmax=1, linewidths=0.4,
                    annot_kws={"color": "black", "fontsize": FONT_MIN}, cbar=cbar,
                    cbar_kws={"label": label, "shrink": 0.8} if cbar else None, ax=axis)
        for row in breaks:
            axis.axhline(row, color="black", linewidth=1.1)
        axis.set_yticklabels([METRIC_LABELS[m] for m in metrics], rotation=0, fontsize=FONT_MIN)
        axis.set_xticklabels(columns, rotation=30, ha="right", fontsize=FONT_MIN)
        axis.set_title(title, fontsize=FONT_TITLE, fontweight="bold")
        axis.set_xlabel("")
        axis.set_ylabel("")
        if cbar:
            axis.figure.axes[-1].yaxis.set_major_formatter(COMMA_TICKS)
            axis.figure.axes[-1].tick_params(labelsize=FONT_MIN)
            axis.figure.axes[-1].yaxis.label.set_size(FONT_MIN)

    draw(axes[0], DIRECT_METRICS, "RdYlGn", "Média (maior é melhor)", "14 métricas: maior é melhor", True,
         HEATMAP_DIRECT_BREAKS)
    draw(axes[1], INVERSE_METRICS, "Greys", "", "3 métricas não interpretáveis (ver texto)", False,
         HEATMAP_INVERSE_BREAKS)
    figure.tight_layout(h_pad=0.8)
    figure.savefig(output_path / "heatmap_comparativo.png", dpi=DPI)
    plt.close(figure)


def load_numbers(data_dir: Path) -> dict[str, Any]:
    """Executa ``calcular_numeros_tcc.calcular`` (mesmo bootstrap, semente e reamostragens do texto)."""
    path = Path(__file__).resolve().with_name("calcular_numeros_tcc.py")
    spec = importlib.util.spec_from_file_location("calcular_numeros_tcc", path)
    if spec is None or spec.loader is None:
        raise SourceDataError(f"Script de números ausente: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.calcular(str(data_dir))


def english_majority_models(numbers: dict[str, Any]) -> frozenset[str]:
    """Modelos cuja maioria das respostas finais está em inglês (``canonico.idioma_contagem``)."""
    counts = numbers["canonico"]["idioma_contagem"]
    return frozenset(NUM_KEYS[k] for k, c in counts.items() if c.get("en", 0) > sum(c.values()) / 2)


def generate_language_faithfulness(means: pd.DataFrame, numbers: dict[str, Any], output_path: Path) -> None:
    """Fidelidade média por modelo e idioma da resposta final, com o n de cada ponto e a média do modelo.

    Referências em cima, compactos abaixo em ordem decrescente de parâmetros; marcador vazado quando n < 10.
    Os valores vêm de ``canonico.faith_en_vs_pt`` (média e n com valor por idioma) e da Tabela 4.2 (média).
    """
    by_language = numbers["canonico"]["faith_en_vs_pt"]
    order = (*REFERENCE_KEYS, *COMPACT_KEYS)
    figure, axis = plt.subplots(figsize=(W_LANGUAGE, H_LANGUAGE))
    styles = {"pt": (COLOR_MID, "o"), "en": (COLOR_EN, "s")}
    for y, key in enumerate(reversed(order)):
        values = by_language[key]
        mean = float(means.loc[NUM_KEYS[key], "faithfulness"])
        present = [lang for lang in ("pt", "en") if values[f"n_{lang}"]]
        points = {lang: values[f"media_{lang}"] for lang in present}
        if len(points) == 2:
            axis.plot(list(points.values()), [y, y], color=COLOR_NEUTRAL, linewidth=0.9, zorder=1)
        axis.plot([mean, mean], [y - 0.3, y + 0.3], color="black", linewidth=1.5, zorder=3)
        for lang in present:
            color, marker = styles[lang]
            n = values[f"n_{lang}"]
            value = points[lang]
            axis.scatter([value], [y], s=34, marker=marker, linewidths=1.2, zorder=4, edgecolors=color,
                         facecolors="white" if n < FEW_ANSWERS else color)
            # Rótulo do lado de fora do par (à esquerda do menor, à direita do maior), longe do traço da média.
            left = len(points) == 2 and value == min(points.values())
            axis.annotate(f"n={n}", (value, y), xytext=(-7 if left else 7, 0), textcoords="offset points",
                          ha="right" if left else "left", va="center", fontsize=FONT_MIN, color=color)
    axis.axhline(len(COMPACT_KEYS) - 0.5, color=COLOR_NEUTRAL, linewidth=0.7, linestyle="--")
    axis.text(0.995, len(order) - 0.5, "referência", ha="right", va="center", fontsize=FONT_MIN, color="#555555",
              style="italic", transform=axis.get_yaxis_transform())
    axis.text(0.995, len(COMPACT_KEYS) - 0.75, "compactos", ha="right", va="center", fontsize=FONT_MIN,
              color="#555555", style="italic", transform=axis.get_yaxis_transform())
    axis.set_yticks(range(len(order)))
    axis.set_yticklabels([NUM_KEYS[k] for k in reversed(order)], fontsize=FONT_MIN)
    axis.set(xlim=(0, 1), ylim=(-0.6, len(order) - 0.2))
    axis.set_xlabel("Fidelidade média", fontsize=FONT_MIN, labelpad=2)
    axis.xaxis.set_major_formatter(COMMA_TICKS)
    axis.tick_params(labelsize=FONT_MIN, pad=2)
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    handles = (
        Line2D([], [], marker="o", linestyle="", color=COLOR_MID, label="respostas em português"),
        Line2D([], [], marker="s", linestyle="", color=COLOR_EN, label="respostas em inglês"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor="white", color=COLOR_NEUTRAL,
               label=f"menos de {FEW_ANSWERS} respostas"),
        Line2D([], [], marker="|", linestyle="", color="black", markersize=9, markeredgewidth=1.5,
               label="média do modelo (Tabela 4.2)"),
    )
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=FONT_MIN,
                  columnspacing=1.5, handletextpad=0.4)
    figure.tight_layout(rect=(0, 0.15, 1, 1))
    figure.savefig(output_path / "fidelidade_idioma.png", dpi=DPI)
    plt.close(figure)


def generate_paired_differences(numbers: dict[str, Any], output_path: Path) -> None:
    """Diferença pareada compacto - melhor modelo de referência na métrica, com IC 95% (``canonico.P1``).

    O ``P1`` guarda referência - compacto; aqui o sinal é invertido (compacto - referência, como no texto).
    Marcador vazado e cinza quando o intervalo inclui zero.
    """
    figure, axes = plt.subplots(1, len(P1_METRICS), figsize=(W_DIFFERENCES, H_DIFFERENCES), sharey=True, sharex=True)
    for axis, (metric, label) in zip(axes, P1_METRICS, strict=True):
        block = numbers["canonico"]["P1"][metric]
        for y, key in enumerate(reversed(COMPACT_KEYS)):
            entry = block["compactos"][key]
            estimate = -entry["est"]
            low, high = -entry["ic"][1], -entry["ic"][0]
            color = COLOR_MID if entry["exclui_zero"] else COLOR_NEUTRAL
            axis.plot([low, high], [y, y], color=color, linewidth=1.6, solid_capstyle="butt")
            axis.scatter([estimate], [y], s=22, zorder=3, linewidths=1.2, edgecolors=color,
                         facecolors=color if entry["exclui_zero"] else "white")
        axis.axvline(0, color="black", linewidth=0.7)
        axis.set_title(f"{label}\n(ref.: {NUM_KEYS[block['ref']]})", fontsize=FONT_MIN)
        axis.set_ylim(-0.6, len(COMPACT_KEYS) - 0.4)
        axis.set_xlim(-0.5, 0.12)
        axis.set_xticks([-0.4, -0.2, 0.0])
        axis.xaxis.set_major_formatter(COMMA_TICKS)
        axis.tick_params(labelsize=FONT_MIN, pad=2)
        axis.grid(axis="y", visible=False)
        axis.grid(axis="x", color="#e5e5e5", linewidth=0.6)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(COMPACT_KEYS)))
    axes[0].set_yticklabels([NUM_KEYS[k] for k in reversed(COMPACT_KEYS)], fontsize=FONT_MIN)
    figure.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.6)  # antes do supxlabel, que o tight_layout superestima
    figure.supxlabel("Diferença compacto \u2212 referência, com IC 95% (marcador vazado: intervalo inclui zero)",
                     fontsize=FONT_MIN, y=0.02)
    figure.savefig(output_path / "diferencas_ic.png", dpi=DPI)
    plt.close(figure)


def generate_individual_metrics(means: pd.DataFrame, output_path: Path) -> None:
    """Comparação por métrica em duas figuras (9 + 8 painéis), cor única; as não interpretáveis em cinza."""
    metrics = (*DIRECT_METRICS, *INVERSE_METRICS)
    order = means.loc[:, DIRECT_METRICS].mean(axis=1).sort_values(ascending=False, kind="stable").index
    parts = {"metricas_individual_1.png": metrics[:9], "metricas_individual_2.png": metrics[9:]}
    for filename, subset in parts.items():
        figure, axes = plt.subplots(5, 2, figsize=(W_WIDE, 8.4))
        for axis, metric in zip(axes.flat, subset, strict=False):
            invalid = metric in INVERSE_METRICS
            title = f"{METRIC_LABELS[metric]}\n({NEUTRAL_NOTE})" if invalid else f"{METRIC_LABELS[metric]}\n(maior é melhor)"
            ranked_bars(axis, means[metric], not invalid, title, "neutral" if invalid else "plain", order=order if invalid else None)
            axis.title.set_fontsize(FONT)
        for axis in list(axes.flat)[len(subset):]:
            axis.set_visible(False)
        figure.tight_layout(h_pad=1.0)
        figure.savefig(output_path / filename, dpi=DPI, bbox_inches="tight")
        plt.close(figure)


LEGADO_OPTION: Final = typer.Option(False, help="Gera também ranking_geral.png e categorias.png, que saíram do texto.")


def main(
    dados: Path = DADOS_OPTION,
    saida: Path = SAIDA_OPTION,
    legado: bool = LEGADO_OPTION,
) -> None:
    """Gera as figuras sem alterar os CSVs de entrada ou arquivos TeX."""
    sns.set_theme(style="whitegrid", context="notebook", rc={"font.size": FONT, "axes.labelsize": FONT})
    means = load_means(dados)
    for name, row in means.assign(mais=means.loc[:, DIRECT_METRICS].mean(axis=1), menos=means.loc[:, INVERSE_METRICS].mean(axis=1)).loc[:, ["mais", "menos"]].iterrows():
        typer.echo(f"{name}: media14={row['mais']:.6f} media3={row['menos']:.6f}")
    saida.mkdir(parents=True, exist_ok=True)
    numbers = load_numbers(dados)
    if legado:
        generate_ranking(means, saida)
        generate_categories(means, saida)
    generate_language_faithfulness(means, numbers, saida)
    generate_paired_differences(numbers, saida)
    generate_heatmap(means, saida, english_majority_models(numbers))
    generate_individual_metrics(means, saida)
    typer.echo(f"Figuras atualizadas em {saida}")


if __name__ == "__main__":
    typer.run(main)
