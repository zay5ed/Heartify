def calculate_reliability_score(
    original_confidence,
    agreement,
    mean_confidence,
    confidence_std,
    entropy
):

    score = (
        original_confidence
        + agreement
        + mean_confidence
        + (1 - confidence_std)
        + (1 - entropy)
    ) / 5

    return score


def reliability_decision(result, threshold):

    score = calculate_reliability_score(
        result["original_confidence"],
        result["agreement"],
        result["mean_confidence"],
        result["confidence_std"],
        result["entropy"]
    )

    accepted = score >= threshold

    return {
        "reliability_score": float(score),
        "accepted": bool(accepted),
        "decision": (
            "ACCEPTED"
            if accepted
            else "REVIEW REQUIRED"
        )
    }