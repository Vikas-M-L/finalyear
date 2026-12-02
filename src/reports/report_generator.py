import os
from datetime import datetime
from typing import Any, Dict, List, Optional
import pandas as pd
from src.config import load_config


def generate_report(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Converts raw sample evaluation outputs into a clean, formatted pandas DataFrame.
    """
    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # Format list columns for clean presentation and CSV export
    for col in ["matched", "missing", "unverified", "extra"]:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: ", ".join(x) if isinstance(x, (list, set, tuple)) else str(x)
            )

    return df


def compute_summary_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes aggregated KPIs and summary statistics across all evaluated samples.
    """
    if "error" in df:
        df = df[df["error"].isna() | df["error"].eq("")]
    if df.empty:
        return {
            "total_samples": 0,
            "avg_adherence": 0.0,
            "avg_hallucination": 0.0,
            "avg_realism": 0.0,
            "avg_final": 0.0,
            "avg_clip": 0.0,
            "clean_rate": 0.0,
            "hallucination_rate": 0.0,
            "clean_samples": 0,
            "hallucinated_samples": 0,
            "clean_rate_pct": 0.0,
            "hallucinated_rate_pct": 0.0,
        }

    total = len(df)
    avg_adh = float(df["adherence_score"].mean()) if "adherence_score" in df else 0.0
    avg_hall = float(df["hallucination_score"].mean()) if "hallucination_score" in df else 0.0
    avg_real = float(df["realism_score"].mean()) if "realism_score" in df else 0.0
    avg_final = float(df["final_score"].mean()) if "final_score" in df else 0.0
    avg_clip = float(df["clip_score"].mean()) if "clip_score" in df else 0.0

    # Samples with hallucination score >= 70 are considered clean/high quality
    review_required = df["review_required"].fillna(False).astype(bool) if "review_required" in df else pd.Series(False, index=df.index)
    clean_count = int(((df["hallucination_score"] >= 70) & ~review_required).sum()) if "hallucination_score" in df else 0
    clean_rate = round((clean_count / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "total_samples": total,
        "avg_adherence": round(avg_adh, 2),
        "avg_hallucination": round(avg_hall, 2),
        "avg_realism": round(avg_real, 2),
        "avg_final": round(avg_final, 2),
        "avg_clip": round(avg_clip, 3),
        "clean_samples": clean_count,
        "clean_rate_pct": clean_rate,
        "hallucinated_samples": total - clean_count,
        "hallucinated_rate_pct": round(100.0 - clean_rate, 1),
    }


def export_report_to_csv(
    df: pd.DataFrame, output_path: Optional[str] = None
) -> str:
    """
    Exports report DataFrame to a timestamped CSV file in the reports directory.
    """
    if output_path is None:
        cfg = load_config()
        reports_dir = cfg.get("paths", {}).get("output_reports_dir", "outputs/reports")
        os.makedirs(reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(reports_dir, f"evaluation_report_{timestamp}.csv")

    df.to_csv(output_path, index=False)
    return output_path
