from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
TCC = Path(os.environ.get("TCC_DIR", RAIZ / "tcc"))
SCRIPT_PATH = RAIZ / "scripts" / "gerar_tabelas.py"
SPEC = importlib.util.spec_from_file_location("gerar_tabelas", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_calculate_means_aggregates_all_csv_rows(tmp_path: Path) -> None:
    # Given: os seis CSVs brutos canônicos e um agregado que não é fonte.
    source_metrics = tuple(MODULE.SOURCE_METRIC_NAMES[metric] for metric in MODULE.METRIC_ORDER)
    metrics = ",".join(source_metrics)
    first_row = ",".join("0.2" for _ in MODULE.METRIC_ORDER)
    second_row = ",".join("0.8" for _ in MODULE.METRIC_ORDER)
    for identifier, filename in MODULE.RAW_RESULT_FILENAMES.items():
        (tmp_path / filename).write_text(f"{metrics}\n{first_row}\n{second_row}\n", encoding="utf-8")
    (tmp_path / "consolidated_means.csv").write_text("modelo,media_geral\nmodelo,0.5\n", encoding="utf-8")

    # When: the experiment data are aggregated.
    result = MODULE.calculate_means(tmp_path)

    # Then: each metric and each directional mean comes from the raw rows.
    model = result.models[0]
    assert model.identifier == "gpt-4o-mini"
    assert model.sample_count == 2
    assert all(value == 0.5 for value in model.metric_means.values())
    assert model.higher_is_better_mean == 0.5
    assert model.lower_is_better_mean == 0.5
    assert model.overall_mean == 0.5


def test_calculate_means_rejects_missing_raw_data(tmp_path: Path) -> None:
    # Given: an empty directory instead of experiment outputs.
    # When / Then: the script refuses to generate tables from no source.
    try:
        MODULE.calculate_means(tmp_path)
    except MODULE.SourceDataError as error:
        assert "SEM FONTE LOCAL" in str(error)
    else:
        raise AssertionError("calculate_means() deveria recusar diretório sem CSVs")


def test_calculate_means_ignores_unavailable_ragas_metric_values(tmp_path: Path) -> None:
    # Given: um valor indisponível de métrica RAGAS entre resultados válidos.
    metrics = tuple(MODULE.SOURCE_METRIC_NAMES[metric] for metric in MODULE.METRIC_ORDER)
    first_row = ["0.2"] * len(metrics)
    second_row = ["0.8"] * len(metrics)
    second_row[metrics.index("noise_sensitivity_relevant")] = ""
    content = f"{','.join(metrics)}\n{','.join(first_row)}\n{','.join(second_row)}\n"
    for filename in MODULE.RAW_RESULT_FILENAMES.values():
        (tmp_path / filename).write_text(content, encoding="utf-8")

    # When: as médias são calculadas diretamente dos CSVs brutos.
    result = MODULE.calculate_means(tmp_path)

    # Then: a média de cada métrica usa somente suas observações disponíveis.
    assert result.models[0].metric_means["noise_sensitivity"] == 0.2
    assert result.models[0].metric_means["context_precision"] == 0.5


def test_compare_with_tex_reports_each_published_value(tmp_path: Path) -> None:
    # Given: tabelas publicadas geradas a partir das médias calculadas.
    metrics = ",".join(MODULE.SOURCE_METRIC_NAMES[metric] for metric in MODULE.METRIC_ORDER)
    values = ",".join("0.5" for _ in MODULE.METRIC_ORDER)
    for filename in MODULE.RAW_RESULT_FILENAMES.values():
        (tmp_path / filename).write_text(f"{metrics}\n{values}\n", encoding="utf-8")
    experiment = MODULE.calculate_means(tmp_path)
    tex_path = tmp_path / "published.tex"
    tex_path.write_text(f"{MODULE.render_ranking(experiment)}\n{MODULE.render_metric_means(experiment)}\n", encoding="utf-8")

    # When: o confronto é emitido contra o LaTeX publicado.
    report = MODULE.compare_with_tex(experiment, tex_path)

    # Then: cada célula comparada exibe os dois valores e o veredito.
    assert len(report) == 114
    assert all("digitado" in line and "calculado" in line and "CONFERE" in line for line in report)


def test_classifications_marks_only_the_three_known_inverse_metrics() -> None:
    # Given: the metric direction registry used by the table generator.
    # When: its classification report is rendered.
    report = MODULE.classifications()

    # Then: the three adverse-event metrics are the only inverse-direction entries.
    assert report.count("menor melhor") == 3
    assert "noise_sensitivity: menor melhor" in report
    assert "harmfulness: menor melhor" in report
    assert "maliciousness: menor melhor" in report


def test_compare_with_tex_locates_every_cell_in_the_tcc_sources(tmp_path: Path) -> None:
    # Given: as fontes do TCC (TCC_DIR) e os seis CSVs canônicos sintéticos.
    tex_path = TCC / "Cap04" / "Secao41_Resultados.tex"
    if not tex_path.is_file():
        pytest.skip(f"fontes do TCC ausentes em {TCC} (defina TCC_DIR)")
    source_metrics = tuple(MODULE.SOURCE_METRIC_NAMES[metric] for metric in MODULE.METRIC_ORDER)
    metrics = ",".join(source_metrics)
    row = ",".join("0.2" for _ in MODULE.METRIC_ORDER)
    for filename in MODULE.RAW_RESULT_FILENAMES.values():
        (tmp_path / filename).write_text(f"{metrics}\n{row}\n", encoding="utf-8")
    result = MODULE.calculate_means(tmp_path)

    # When / Then: o confronto acha cada valor publicado (os vereditos de divergência não importam aqui).
    differences = MODULE.compare_with_tex(result, tex_path)
    assert differences
    assert all("não localizada" not in difference for difference in differences)
