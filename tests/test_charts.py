import pandas as pd
import pytest

from src.reports.charts import (
    create_gauge_chart,
    create_penalty_breakdown_chart,
    create_radar_chart,
    create_scatter_plot,
    create_score_distribution_chart,
)


@pytest.fixture
def report():
    return pd.DataFrame([
        {"prompt": "a red car", "adherence_score": 70.0, "hallucination_score": 80.0,
         "realism_score": 60.0, "final_score": 70.0, "clip_score": 0.3,
         "missing": "wheel", "extra": "", "color_mismatches": 1, "anatomy_anomaly_score": 0.0},
        {"prompt": "a blue bicycle", "adherence_score": 80.0, "hallucination_score": 90.0,
         "realism_score": 70.0, "final_score": 80.0, "clip_score": 0.4,
         "missing": "", "extra": "tree", "color_mismatches": 0, "anatomy_anomaly_score": 0.2},
    ])


@pytest.mark.parametrize("sample_count", [1, 2])
def test_all_result_charts_accept_single_and_multiple_samples(report, sample_count):
    report = report.head(sample_count)
    distribution = create_score_distribution_chart(report)
    scatter = create_scatter_plot(report)
    penalties = create_penalty_breakdown_chart(report)
    sample = report.iloc[0].to_dict()
    figures = [distribution, scatter, penalties, create_radar_chart(sample), create_gauge_chart(sample["final_score"])]
    for figure in figures:
        assert figure.to_json(validate=True)
        assert len(figure.data) > 0
    assert distribution.layout.yaxis.title.text == "Score (0 - 100)"
    assert scatter.layout.xaxis.title.text == "Prompt Adherence Score"
    assert scatter.layout.yaxis.title.text == "Visual Realism Score"
    assert penalties.layout.xaxis.title.text == "Total Incidents Detected"
    assert sum(len(trace.x) for trace in scatter.data) == sample_count
    assert "Consistency Estimate" not in create_radar_chart(sample).data[0].theta
    assert all(trace.name != "Consistency Estimate" for trace in distribution.data)
