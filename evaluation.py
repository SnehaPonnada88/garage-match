"""Offline evaluation of ranking policies against simulated customers.

A "policy" is any function that, given a request case, returns which garages to show (top 5).
We measure each policy on a fresh set of simulated requests that the learning step never saw.

Metrics (all computed from the simulator's known truth, as expectations rather than random draws,
so results do not jump around between runs):
  NDCG@5            Are the garages that are truly best near the top? 1.0 = perfect order.
                    (Relevance = how much better than booking nothing the garage truly is.)
  Booking rate      Expected share of requests that end in a booking.
  Top-1 booking     Expected share of requests where the #1 garage is booked.
  Completed jobs    Expected share of requests that end in a completed job.
  Over-budget shown Share of shown garages priced above the customer's budget.
  Busiest-3 share   Share of all customer attention that goes to the 3 most-shown garages.
  Exposure Gini     Inequality of attention across all garages: 0 = perfectly even, 1 = one garage gets all.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from simulation import NO_BOOKING_SCORE, POSITION_EXAMINE, TOP_K, choice_probabilities, order_by_score, true_scores, weights_to_vector

# How quickly "recent workload" forgets old requests (0.99 ≈ remembers the last ~100 requests).
LOAD_MEMORY_DECAY = 0.99


def ndcg_at_k(case: dict, shown: np.ndarray, k: int = TOP_K) -> float:
    """Normalised discounted cumulative gain.

    relevance = how much better a garage truly is than booking nothing: max(0, true_score − NO_BOOKING_SCORE)
    DCG = Σ relevance_i / log2(position_i + 1); NDCG = DCG / best possible DCG.
    If no garage is worth booking, every order is equally good and NDCG is 1.
    """
    relevance = np.maximum(0.0, true_scores(case) - NO_BOOKING_SCORE)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((relevance[shown[:k]] * discounts[: len(shown[:k])]).sum())
    ideal = np.sort(relevance)[::-1][:k]
    ideal_dcg = float((ideal * discounts[: len(ideal)]).sum())
    return dcg / ideal_dcg if ideal_dcg > 0 else 1.0


def gini(values: np.ndarray) -> float:
    """Gini coefficient of non-negative values: 0 = equal, close to 1 = concentrated."""
    values = np.sort(np.asarray(values, dtype=float))
    total = values.sum()
    if total == 0:
        return 0.0
    count = len(values)
    positions = np.arange(1, count + 1)
    return float((2 * (positions * values).sum()) / (count * total) - (count + 1) / count)


def rank_case_with_load_penalty(
    case: dict, weights: dict[str, float], recent_exposure: dict[str, float], penalty_strength: float
) -> np.ndarray:
    """Multi-objective ranking: match score minus a penalty for garages already getting too much attention.

    adjusted = match_score − λ · 100 · max(0, garage_share_of_recent_attention − fair_share)
    fair_share = 1 / number of garages. λ (penalty_strength) is the dial between
    "always show the best match" (λ = 0) and "spread work around" (large λ).
    """
    scores = 100 * case["features"] @ weights_to_vector(weights)
    total_recent = sum(recent_exposure.values())
    if penalty_strength > 0 and total_recent > 0:
        fair_share = 1.0 / len(recent_exposure)
        shares = np.array([recent_exposure[garage_id] / total_recent for garage_id in case["garage_ids"]])
        scores = scores - penalty_strength * 100 * np.maximum(0.0, shares - fair_share)
    return order_by_score(case, scores)[:TOP_K]


def evaluate_policy(
    cases: list[dict],
    policy: Callable[[dict, dict[str, float]], np.ndarray],
    all_garage_ids: list[str],
) -> dict[str, float]:
    """Run a policy over every case in order and average the metrics.

    The policy receives (case, recent_exposure) so that workload-aware policies can use it;
    simple policies just ignore the second argument.
    """
    recent_exposure = {garage_id: 0.0 for garage_id in all_garage_ids}
    total_exposure = {garage_id: 0.0 for garage_id in all_garage_ids}
    ndcg_values, booking, top1, completed, over_budget = [], [], [], [], []

    for case in cases:
        shown = policy(case, recent_exposure)
        booking_probs, _ = choice_probabilities(case, shown)

        ndcg_values.append(ndcg_at_k(case, shown))
        booking.append(booking_probs.sum())
        top1.append(booking_probs[0])
        completed.append((booking_probs * case["completion_rate"][shown]).sum())
        over_budget.append((case["price_qar"][shown] > case["request"]["budget_qar"]).mean())

        # Attention each shown garage receives = chance its position is looked at.
        for garage_id in recent_exposure:
            recent_exposure[garage_id] *= LOAD_MEMORY_DECAY
        for position, index in enumerate(shown):
            garage_id = case["garage_ids"][index]
            recent_exposure[garage_id] += POSITION_EXAMINE[position]
            total_exposure[garage_id] += POSITION_EXAMINE[position]

    exposure = np.array(list(total_exposure.values()))
    busiest_three = np.sort(exposure)[::-1][:3].sum() / exposure.sum() if exposure.sum() > 0 else 0.0
    return {
        "NDCG@5": float(np.mean(ndcg_values)),
        "Booking rate": float(np.mean(booking)),
        "Top-1 booking": float(np.mean(top1)),
        "Completed jobs": float(np.mean(completed)),
        "Over-budget shown": float(np.mean(over_budget)),
        "Busiest-3 share": float(busiest_three),
        "Exposure Gini": gini(exposure),
    }


def tradeoff_sweep(
    cases: list[dict],
    weights: dict[str, float],
    penalty_strengths: list[float],
    all_garage_ids: list[str],
) -> pd.DataFrame:
    """Evaluate the load-penalty ranking at several λ values to map the quality-vs-fairness trade-off."""
    rows = []
    for strength in penalty_strengths:

        def policy(case: dict, recent_exposure: dict[str, float], strength: float = strength) -> np.ndarray:
            return rank_case_with_load_penalty(case, weights, recent_exposure, strength)

        metrics = evaluate_policy(cases, policy, all_garage_ids)
        rows.append({"Fairness strength (λ)": strength, **metrics})
    return pd.DataFrame(rows)
