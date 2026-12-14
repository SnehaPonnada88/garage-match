"""Tests for the simulator, weight learning, evaluation metrics and Bayesian ratings."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import CUSTOMER_LOCATIONS, load_garages  # noqa: E402
from evaluation import evaluate_policy, gini, ndcg_at_k, rank_case_with_load_penalty, tradeoff_sweep  # noqa: E402
from learning import apply_bayesian_ratings, bayesian_rating, fit_choice_model, weights_from_theta  # noqa: E402
from ranking import WEIGHTS, rank_multi_factor  # noqa: E402
from simulation import (  # noqa: E402
    TRUE_WEIGHTS,
    build_cases,
    choice_probabilities,
    generate_requests,
    rank_case_by_distance,
    rank_case_by_weights,
    simulate_feedback_logs,
    true_scores,
)


@pytest.fixture(scope="module")
def garages():
    return load_garages()


@pytest.fixture(scope="module")
def cases(garages):
    return build_cases(garages, generate_requests(300, seed=3))


# --- Simulator -------------------------------------------------------------

def test_simulated_requests_are_reproducible():
    assert generate_requests(50, seed=1) == generate_requests(50, seed=1)
    assert generate_requests(50, seed=1) != generate_requests(50, seed=2)


def test_fast_ranker_matches_the_app_ranking(garages, cases):
    """The simulator must rank exactly like ranking.rank_multi_factor, or the evaluation is meaningless."""
    for case in cases[:40]:
        request = case["request"]
        lat, lon = CUSTOMER_LOCATIONS[request["location"]]
        app_order = rank_multi_factor(
            garages, request["repair_type"], lat, lon, request["budget_qar"], request["vehicle_type"]
        )["garage_id"].tolist()
        fast_order = case["garage_ids"][rank_case_by_weights(case, WEIGHTS)].tolist()
        assert fast_order == app_order


def test_choice_probabilities_sum_to_one_and_favour_top_positions(cases):
    case = next(c for c in cases if len(c["garage_ids"]) >= 2)
    shown = rank_case_by_weights(case, WEIGHTS)
    booking, no_booking = choice_probabilities(case, shown)
    assert booking.sum() + no_booking == pytest.approx(1.0)
    # Same garage shown first vs second: position 1 gets the higher booking chance.
    first = choice_probabilities(case, shown[:2])[0][0]
    second = choice_probabilities(case, shown[:2][::-1])[0][1]
    assert first > second


# --- Learning --------------------------------------------------------------

def test_position_corrected_learning_recovers_hidden_weights(garages):
    cases = build_cases(garages, generate_requests(4000, seed=11))
    logs = simulate_feedback_logs(cases, WEIGHTS, seed=12)
    learned = weights_from_theta(fit_choice_model(logs, correct_position_bias=True)[0])
    for factor, true_weight in TRUE_WEIGHTS.items():
        assert learned[factor] == pytest.approx(true_weight, abs=0.05), factor
    assert sum(learned.values()) == pytest.approx(1.0)


def test_weights_from_theta_drops_negatives_and_normalises():
    weights = weights_from_theta(np.array([2.0, -1.0, 2.0, 0.0, 0.0, 0.0]))
    assert weights["price"] == 0.0
    assert weights["expertise"] == pytest.approx(0.5)
    assert sum(weights.values()) == pytest.approx(1.0)
    equal = weights_from_theta(np.zeros(6))
    assert all(value == pytest.approx(1 / 6) for value in equal.values())


# --- Evaluation ------------------------------------------------------------

def test_ndcg_is_one_for_the_ideal_order_and_lower_for_a_bad_one(cases):
    case = next(c for c in cases if np.ptp(true_scores(c)) > 0.1 and len(c["garage_ids"]) >= 5)
    ideal = np.argsort(-true_scores(case))[:5]
    worst = np.argsort(true_scores(case))[:5]
    assert ndcg_at_k(case, ideal) == pytest.approx(1.0)
    assert ndcg_at_k(case, worst) < ndcg_at_k(case, ideal)


def test_gini():
    assert gini(np.array([5.0, 5.0, 5.0])) == pytest.approx(0.0)
    assert gini(np.array([0.0, 0.0, 9.0])) == pytest.approx(2 / 3)
    assert gini(np.zeros(4)) == 0.0


def test_truth_policy_beats_baseline(garages, cases):
    ids = sorted(garages["garage_id"])
    truth = evaluate_policy(cases, lambda case, load: rank_case_by_weights(case, TRUE_WEIGHTS), ids)
    baseline = evaluate_policy(cases, lambda case, load: rank_case_by_distance(case), ids)
    assert truth["NDCG@5"] > baseline["NDCG@5"]
    assert truth["Booking rate"] > baseline["Booking rate"]


def test_zero_fairness_strength_equals_plain_ranking(garages, cases):
    ids = sorted(garages["garage_id"])
    plain = evaluate_policy(cases, lambda case, load: rank_case_by_weights(case, WEIGHTS), ids)
    swept = tradeoff_sweep(cases, WEIGHTS, [0.0], ids).iloc[0]
    for metric, value in plain.items():
        assert swept[metric] == pytest.approx(value)


def test_stronger_fairness_spreads_exposure(garages, cases):
    ids = sorted(garages["garage_id"])
    sweep = tradeoff_sweep(cases, WEIGHTS, [0.0, 5.0], ids)
    assert sweep.iloc[1]["Exposure Gini"] < sweep.iloc[0]["Exposure Gini"]


def test_load_penalty_demotes_an_overexposed_garage(cases):
    case = next(c for c in cases if len(c["garage_ids"]) >= 3)
    top = case["garage_ids"][rank_case_by_weights(case, WEIGHTS)[0]]
    recent = {garage_id: 1.0 for garage_id in case["garage_ids"]}
    recent[top] = 1000.0  # this garage has had almost all recent attention
    reranked = rank_case_with_load_penalty(case, WEIGHTS, recent, penalty_strength=5.0)
    assert case["garage_ids"][reranked[0]] != top


# --- Bayesian ratings ------------------------------------------------------

def test_bayesian_rating_shrinks_small_samples_more():
    few = bayesian_rating(5.0, 3, prior_mean=4.0, prior_count=20)
    many = bayesian_rating(4.8, 500, prior_mean=4.0, prior_count=20)
    assert few == pytest.approx(95 / 23)
    assert many == pytest.approx(4.769, abs=1e-3)
    assert many > few
    assert bayesian_rating(4.5, 10, prior_mean=4.0, prior_count=0) == pytest.approx(4.5)


def test_bayesian_rating_handles_missing_values():
    assert math.isnan(bayesian_rating(float("nan"), 50, prior_mean=4.0))
    assert bayesian_rating(5.0, float("nan"), prior_mean=4.0) == pytest.approx(4.0)


def test_apply_bayesian_ratings_keeps_raw_values(garages):
    adjusted = apply_bayesian_ratings(garages)
    assert (adjusted["raw_rating"] == garages["customer_rating"]).all()
    few_reviews = adjusted.set_index("garage_id").loc["G06"]  # 4.9 stars from 5 reviews
    assert few_reviews["customer_rating"] < few_reviews["raw_rating"]
