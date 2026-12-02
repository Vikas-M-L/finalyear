"""User-facing labels for estimates, independent of chart rendering."""
HALLUCINATION_LABELS = {
    "possible": "Possible hallucination indicators",
    "inconclusive": "Inconclusive - verification needed",
    "no_indicators": "No hallucination indicators found",
}


def hallucination_assessment(result):
    """Keep unknown details separate from positive model signals."""
    indicators = result.get("hallucination_indicators", []) or []
    status = result.get("hallucination_status")
    if status not in HALLUCINATION_LABELS:
        status = "possible" if indicators else (
            "inconclusive" if result.get("unverified") or result.get("review_required") or result.get("warnings")
            else "no_indicators"
        )
    return HALLUCINATION_LABELS[status], indicators, status
