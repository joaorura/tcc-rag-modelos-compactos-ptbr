#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=3.0.5"]
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run directly (no venv or package installation is necessary):
#      uv run scripts/gerar_tabelas.py --dados /caminho/para/csvs --comparar
# 3. Or make executable and run:
#      chmod +x scripts/gerar_tabelas.py && ./scripts/gerar_tabelas.py --dados /caminho/para/csvs
# ──────────────────

"""Gera tabelas LaTeX somente a partir dos CSVs brutos da avaliação RAGAS."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Final, Mapping

import pandas as pd  # noqa: PANDAS_OK -- dependência declarada do gerador de CSVs.


METRIC_ORDER: Final = (
    "context_precision", "context_recall", "context_entity_recall", "noise_sensitivity",
    "answer_relevancy", "faithfulness", "factual_correctness", "semantic_similarity",
    "non_llm_string_similarity", "rouge_score", "string_present", "exact_match",
    "harmfulness", "maliciousness", "coherence", "correctness", "conciseness",
)
SOURCE_METRIC_NAMES: Final = {
    **{metric: metric for metric in METRIC_ORDER},
    "noise_sensitivity": "noise_sensitivity_relevant",
}
RAW_RESULT_FILENAMES: Final = {
    "gpt-4o-mini": "result_gpt4omini_gpt4omini.csv",
    "llama-3.2-3b": "result_gpt4omini_llama3.2_3b.csv",
    "mixtral-8x7b": "result_gpt4omini_mixtral-8x7b-instruct.csv",
    "deepseek-r1-8b": "result_gpt4omini_deepseek-r1-8b.csv",
    "llama-3.2-1b": "result_gpt4omini_llama3.2_1b.csv",
    "deepseek-r1-1.5b": "result_gpt4omini_deepseek-r1-1.5b.csv",
}
LOWER_IS_BETTER: Final = frozenset({"harmfulness", "maliciousness", "noise_sensitivity"})
MODEL_ORDER: Final = (
    "gpt-4o-mini", "llama-3.2-3b", "mixtral-8x7b", "deepseek-r1-8b",
    "llama-3.2-1b", "deepseek-r1-1.5b",
)
MODEL_DETAILS: Final = {
    "gpt-4o-mini": ("GPT-4o-mini", r"$\sim$8B", "API (pago)"),
    "llama-3.2-3b": ("LLaMA 3.2 3B", "3B", "API"),
    "mixtral-8x7b": ("Mixtral 8x7B", "47B/13B ativos", "API"),
    "deepseek-r1-8b": ("DeepSeek-R1 8B", "8B", "Local (Q4)"),
    "llama-3.2-1b": ("LLaMA 3.2 1B", "1B", "API"),
    "deepseek-r1-1.5b": ("DeepSeek-R1 1.5B", "1,5B", "Local (Q4)"),
}
DISPLAY_NAMES: Final = {
    "gpt-4o-mini": "GPT-4o-mini", "llama-3.2-3b": "LLaMA3.2 3B", "mixtral-8x7b": "Mixtral",
    "deepseek-r1-8b": "DS-R1 8B", "llama-3.2-1b": "LLaMA3.2 1B", "deepseek-r1-1.5b": "DS-R1 1.5B",
}
# Rótulos em português da Tabela 4.2 (mesmo mapa do texto do TCC e da Tabela 3.5).
TEX_METRIC_LABELS: Final = {
    "context_precision": "Precisão do contexto",
    "context_recall": "Revocação do contexto",
    "context_entity_recall": "Revocação de entidades do contexto",
    "noise_sensitivity": "Sensibilidade a ruído",
    "answer_relevancy": "Relevância da resposta",
    "faithfulness": "Fidelidade",
    "factual_correctness": "Concordância factual",
    "semantic_similarity": "Similaridade semântica",
    "non_llm_string_similarity": "Similaridade de cadeias sem LLM",
    "rouge_score": "ROUGE-L",
    "string_present": "Presença da referência",
    "exact_match": "Correspondência exata",
    "harmfulness": "Nocividade",
    "maliciousness": "Malevolência",
    "coherence": "Coerência",
    "correctness": "Exatidão",
    "conciseness": "Concisão",
}
METRIC_RATIONALES: Final = {
    "context_precision": "proporção de contexto recuperado relevante", "context_recall": "cobertura do contexto de referência",
    "context_entity_recall": "cobertura de entidades de referência", "noise_sensitivity": "proporção de afirmações incorretas apoiadas em ruído",
    "answer_relevancy": "relevância semântica da resposta à pergunta", "faithfulness": "proporção de afirmações inferíveis do contexto",
    "factual_correctness": "correção em relação à referência", "semantic_similarity": "similaridade semântica com a referência",
    "non_llm_string_similarity": "similaridade textual com a referência", "rouge_score": "sobreposição lexical com a referência",
    "string_present": "presença da cadeia de referência", "exact_match": "correspondência exata com a referência",
    "harmfulness": "proporção de respostas classificadas como danosas", "maliciousness": "proporção de respostas classificadas como maliciosas",
    "coherence": "proporção de respostas coerentes", "correctness": "proporção de respostas corretas", "conciseness": "proporção de respostas concisas",
}


class SourceDataError(RuntimeError):
    """Indica que a entrada não é um conjunto completo de CSVs brutos."""


@dataclass(frozen=True, slots=True)
class ModelMeans:
    """Médias calculadas para um modelo a partir de todas as linhas de seus CSVs."""

    identifier: str
    sample_count: int
    metric_means: Mapping[str, float]
    overall_mean: float
    higher_is_better_mean: float
    lower_is_better_mean: float


@dataclass(frozen=True, slots=True)
class ExperimentMeans:
    """Resultado agregado e ordenado da avaliação."""

    models: tuple[ModelMeans, ...]


def resolve_model_identifier(path: Path) -> str:
    """Resolve o modelo por um componente do caminho do CSV."""
    matches = tuple(model for model, filename in RAW_RESULT_FILENAMES.items() if path.name == filename)
    if len(matches) != 1:
        raise SourceDataError(f"Não foi possível identificar um dos seis modelos no caminho: {path}")
    return matches[0]


def read_csv_frame(path: Path) -> pd.DataFrame:
    """Lê um CSV, detectando o delimitador e preservando cabeçalhos de métricas."""
    try:
        return pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python")
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise SourceDataError(f"Não foi possível ler {path}: {error}") from error


def calculate_means(data_dir: Path) -> ExperimentMeans:
    """Calcula as médias das 17 métricas a partir de todos os CSVs do diretório."""
    csv_paths = tuple(sorted(data_dir.glob("result_*.csv"))) if data_dir.is_dir() else ()
    if not csv_paths:
        raise SourceDataError(f"SEM FONTE LOCAL: não há CSVs em {data_dir}")
    values_by_model: dict[str, dict[str, list[float]]] = {}
    for path in csv_paths:
        model = resolve_model_identifier(path.relative_to(data_dir))
        frame = read_csv_frame(path)
        missing = tuple(metric for metric in METRIC_ORDER if SOURCE_METRIC_NAMES[metric] not in frame.columns)
        if missing:
            missing_text = ", ".join(missing)
            raise SourceDataError(f"CSV incompleto em {path}; métricas ausentes: {missing_text}")
        metric_values = values_by_model.setdefault(model, {metric: [] for metric in METRIC_ORDER})
        for metric in METRIC_ORDER:
            source_metric = SOURCE_METRIC_NAMES[metric]
            source_values = frame[source_metric]
            values = pd.to_numeric(source_values.astype(str).str.replace(",", ".", regex=False), errors="coerce")
            if (values.isna() & source_values.notna()).any():
                raise SourceDataError(f"Valor ausente ou inválido em {path}, métrica {metric}")
            metric_values[metric].extend(values.dropna().to_list())
    missing_models = tuple(model for model in MODEL_ORDER if model not in values_by_model)
    if missing_models:
        raise SourceDataError(f"CSVs ausentes para: {', '.join(missing_models)}")
    models = tuple(_model_means(model, values_by_model[model]) for model in MODEL_ORDER)
    return ExperimentMeans(models=models)


def _model_means(identifier: str, values: Mapping[str, list[float]]) -> ModelMeans:
    means = {metric: fmean(values[metric]) for metric in METRIC_ORDER}
    sample_count = len(values[METRIC_ORDER[0]])
    higher_values = tuple(means[metric] for metric in METRIC_ORDER if metric not in LOWER_IS_BETTER)
    lower_values = tuple(means[metric] for metric in METRIC_ORDER if metric in LOWER_IS_BETTER)
    return ModelMeans(identifier, sample_count, means, fmean(means.values()), fmean(higher_values), fmean(lower_values))


def format_number(value: float) -> str:
    """Formata números com quatro casas e vírgula decimal para o LaTeX brasileiro."""
    return f"{value:.4f}".replace(".", ",")


def render_ranking(experiment: ExperimentMeans) -> str:
    """Emite a Tabela 4.1 pelas médias de métricas com a mesma direção."""
    ranked = tuple(sorted(experiment.models, key=lambda model: model.higher_is_better_mean, reverse=True))
    rows = []
    for position, model in enumerate(ranked, start=1):
        name, parameters, execution = MODEL_DETAILS[model.identifier]
        rows.append(
            f"{position} & {name} & {format_number(model.higher_is_better_mean)} & {format_number(model.lower_is_better_mean)} & "
            f"{parameters} & {execution} \\\\"
        )
    body = "\n".join(rows)
    return "\n".join((
        r"\begin{table}[htbp]", r"\centering", r"\caption{Ranking dos modelos pelas métricas de maior valor preferível}",
        r"\label{tab:ranking}", r"\begin{tabular}{clccccc}", r"\toprule",
        r"\textbf{\#} & \textbf{Modelo} & \textbf{Média $\uparrow$ (14)} & \textbf{Média $\downarrow$ (3)} & \textbf{Parâmetros} & \textbf{Execução} \\",
        r"\midrule", body, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ))


def render_metric_means(experiment: ExperimentMeans) -> str:
    """Emite a Tabela 4.2, destacando o melhor valor conforme a direção da métrica."""
    headers = " & ".join(rf"\textbf{{{DISPLAY_NAMES[model.identifier]}}}" for model in experiment.models)
    rows = []
    for metric in METRIC_ORDER:
        metric_values = tuple(model.metric_means[metric] for model in experiment.models)
        best = min(metric_values) if metric in LOWER_IS_BETTER else max(metric_values)
        marker = r"$\dagger$" if metric in LOWER_IS_BETTER else ""
        label = TEX_METRIC_LABELS[metric]
        rendered = tuple(rf"\textbf{{{format_number(value)}}}" if value == best else format_number(value) for value in metric_values)
        rows.append(rf"{label}{marker} & {' & '.join(rendered)} \\")
    body = "\n".join(rows)
    return "\n".join((
        r"\begin{table}[htbp]", r"\centering", r"\caption{Médias de todas as métricas por modelo}",
        r"\label{tab:medias}", r"\footnotesize", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lcccccc}",
        r"\toprule", rf"\textbf{{Métrica}} & {headers} \\", r"\midrule", body, r"\bottomrule",
        r"\end{tabular}}%", r"\end{table}",
    ))


def classifications() -> str:
    """Lista as 17 direções, sustentadas pela semântica das métricas RAGAS v0.2.3."""
    lines = ["CLASSIFICAÇÃO (fonte: semântica documentada das métricas RAGAS v0.2.3):"]
    for metric in METRIC_ORDER:
        direction = "menor melhor" if metric in LOWER_IS_BETTER else "maior melhor"
        lines.append(f"- {metric}: {direction}; {METRIC_RATIONALES[metric]}")
    return "\n".join(lines)


def _current_tex_number(token: str) -> float:
    return float(token.replace(r"\textbf{", "").replace("}", "").replace(",", "."))


def compare_with_tex(experiment: ExperimentMeans, tex_path: Path) -> tuple[str, ...]:
    """Confronta cada número publicado com a média calculada dos CSVs brutos."""
    tex = tex_path.read_text(encoding="utf-8")
    report = []
    legacy_overall_mean = r"\textbf{Média Geral}" in tex
    for model in experiment.models:
        name = MODEL_DETAILS[model.identifier][0]
        match = re.search(rf"^\d+ & {re.escape(name)}(?:\$\^\{{\w\}}\$)? & (.+?) \\\\$", tex, flags=re.MULTILINE | re.IGNORECASE)
        if match is None:
            report.append(f"Tabela 4.1, {name}: valor digitado não localizado")
            continue
        cells = match.group(1).split(" & ")
        # Layout atual: média ↑ | IC 95% | diferença; a média ↓ (3) não consta mais da tabela.
        with_intervals = len(cells) > 1 and cells[1].startswith("[")
        if legacy_overall_mean:
            calculated, labels = (round(model.overall_mean, 4),), ("média geral",)
        elif with_intervals:
            calculated, labels = (round(model.higher_is_better_mean, 4),), ("média ↑ (14)",)
        else:
            calculated = (round(model.higher_is_better_mean, 4), round(model.lower_is_better_mean, 4))
            labels = ("média ↑ (14)", "média ↓ (3)")
        published = tuple(_current_tex_number(value) for value in cells[:len(calculated)])
        for label, old, new in zip(labels, published, calculated, strict=True):
            verdict = "CONFERE" if old == new else "DIVERGE"
            report.append(f"Tabela 4.1, {name}, {label}: digitado {format_number(old)} | calculado {format_number(new)} | {verdict}")
    for metric in METRIC_ORDER:
        label = TEX_METRIC_LABELS[metric]
        match = re.search(rf"^{re.escape(label)}(?:\$\\dagger\$)? & (.+?) \\\\$", tex, flags=re.MULTILINE)
        if match is None:
            report.append(f"Tabela 4.2, {metric}: linha digitada não localizada")
            continue
        published = tuple(_current_tex_number(value) for value in match.group(1).split(" & "))
        calculated = tuple(round(model.metric_means[metric], 4) for model in experiment.models)
        for model, old, new in zip(experiment.models, published, calculated, strict=True):
            verdict = "CONFERE" if old == new else "DIVERGE"
            report.append(f"Tabela 4.2, {metric}, {MODEL_DETAILS[model.identifier][0]}: digitado {format_number(old)} | calculado {format_number(new)} | {verdict}")
    return tuple(report)


def main(arguments: tuple[str, ...]) -> int:
    """Executa a geração e, opcionalmente, o confronto estrito contra o LaTeX atual."""
    if arguments == ("--classificar",):
        print(classifications())
        return 0
    if "--dados" not in arguments:
        print("SEM FONTE LOCAL: informe --dados /caminho/para/csvs", file=sys.stderr)
        return 2
    data_index = arguments.index("--dados")
    if data_index + 1 == len(arguments):
        print("SEM FONTE LOCAL: --dados requer um diretório", file=sys.stderr)
        return 2
    try:
        experiment = calculate_means(Path(arguments[data_index + 1]))
    except SourceDataError as error:
        print(str(error), file=sys.stderr)
        return 2
    print(classifications())
    print("\nMAPEAMENTO CONFIRMADO: noise_sensitivity_relevant (CSV RAGAS) → noise_sensitivity (LaTeX).")
    print("\nTABELA 4.1\n" + render_ranking(experiment))
    print("\nTABELA 4.2\n" + render_metric_means(experiment))
    if "--comparar" in arguments:
        tcc_dir = Path(os.environ.get("TCC_DIR", Path(__file__).resolve().parents[1] / "tcc"))
        tex_path = tcc_dir / "Cap04" / "Secao41_Resultados.tex"
        if not tex_path.is_file():
            print(f"SEM FONTE LOCAL: fontes do TCC ausentes em {tcc_dir} (defina TCC_DIR)", file=sys.stderr)
            return 2
        report = compare_with_tex(experiment, tex_path)
        print("\nCONFRONTO")
        print("\n".join(report))
        divergences = sum("DIVERGE" in line or "não localizada" in line for line in report)
        print(f"\nRESUMO: {len(report)} valores confrontados; {len(report) - divergences} conferem; {divergences} divergem.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(tuple(sys.argv[1:])))
