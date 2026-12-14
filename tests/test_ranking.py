"""Basic tests for the GarageMatch ranking algorithms."""

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import clean_garage_data, load_garages  # noqa: E402
from ranking import (  # noqa: E402
    WEIGHTS,
    availability_score,
    compute_final_score,
    distance_score,
    expertise_score,
    find_eligible_garages,
    haversine_km,
    price_score,
    rank_baseline,
    rank_multi_factor,
    reliability_score,
    response_speed_score,
    validate_weights,
)

WEST_BAY = (25.3220, 51.5280)


def make_garages(rows: list[dict]) -> pd.DataFrame:
    """Build a cleaned garage table from minimal dictionaries, filling sensible defaults."""
    defaults = {
        "garage_name": "Test Garage",
        "area": "Test",
        "specialties": "brakes",
        "core_specialties": "",
        "vehicle_types": "sedan;suv",
        "latitude": WEST_BAY[0],
        "longitude": WEST_BAY[1],
        "estimated_price_qar": 500,
        "customer_rating": 4.0,
        "job_completion_rate": 0.9,
        "availability": "available",
        "avg_response_minutes": 30,
    }
    return clean_garage_data(pd.DataFrame([{**defaults, **row} for row in rows]))


# --- Distance ---------------------------------------------------------------

def test_haversine_zero_for_same_point():
    assert haversine_km(25.3, 51.5, 25.3, 51.5) == pytest.approx(0.0)


def test_haversine_one_degree_latitude_is_about_111_km():
    assert haversine_km(25.0, 51.5, 26.0, 51.5) == pytest.approx(111.19, abs=0.1)


def test_haversine_west_bay_to_al_wakrah_is_realistic():
    # Roughly 17–18 km in a straight line.
    distance = haversine_km(25.3220, 51.5280, 25.1716, 51.6034)
    assert 16 < distance < 19
    assert distance == pytest.approx(haversine_km(25.1716, 51.6034, 25.3220, 51.5280))


# --- Normalisation and score calculation ------------------------------------

def test_weights_are_valid_and_sum_to_one():
    validate_weights(WEIGHTS)
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)


def test_invalid_weights_are_rejected():
    bad = dict(WEIGHTS, price=0.5)
    with pytest.raises(ValueError):
        validate_weights(bad)


@pytest.mark.parametrize("value", [-5, 0, 3, 15, 30, 100, 1000])
def test_distance_and_response_scores_stay_in_unit_range(value):
    assert 0.0 <= distance_score(value) <= 1.0
    assert 0.0 <= response_speed_score(value) <= 1.0


def test_individual_factor_scores():
    assert distance_score(0) == 1.0
    assert distance_score(15) == pytest.approx(0.5)
    assert distance_score(45) == 0.0
    assert availability_score("available") == 1.0
    assert availability_score("Limited ") == 0.5
    assert availability_score("unavailable") == 0.0
    assert response_speed_score(5) == 1.0
    assert response_speed_score(120) == 0.0
    assert reliability_score(5.0, 1.0) == pytest.approx(1.0)
    assert reliability_score(1.0, 0.0) == pytest.approx(0.0)
    assert reliability_score(5.0, 0.5) == pytest.approx(0.6)   # 50% completion is the floor
    assert reliability_score(3.0, 0.75) == pytest.approx(0.6 * 0.5 + 0.4 * 0.5)
    assert expertise_score("brakes", ["brakes", "ac"], ["brakes"]) == 1.0
    assert expertise_score("ac", ["brakes", "ac"], ["brakes"]) == 0.6
    assert expertise_score("engine", ["brakes", "ac"], ["brakes"]) == 0.0


def test_final_score_is_weighted_sum():
    perfect = {factor: 1.0 for factor in WEIGHTS}
    assert compute_final_score(perfect) == pytest.approx(1.0)
    only_price = {factor: 0.0 for factor in WEIGHTS}
    only_price["price"] = 1.0
    assert compute_final_score(only_price) == pytest.approx(WEIGHTS["price"])


def test_contributions_add_up_to_final_score():
    garages = load_garages()
    ranked = rank_multi_factor(garages, "brakes", *WEST_BAY, budget_qar=600, top_n=None)
    for _, garage in ranked.iterrows():
        total = sum(garage[f"contribution_{factor}"] for factor in WEIGHTS)
        assert total == pytest.approx(garage["final_score"], abs=1e-4)
        assert 0.0 <= garage["final_score"] <= 100.0


# --- Eligibility -----------------------------------------------------------

def test_garages_without_requested_repair_are_excluded():
    garages = make_garages([
        {"garage_id": "A", "specialties": "brakes;tyres"},
        {"garage_id": "B", "specialties": "ac;electrical"},
        {"garage_id": "C", "specialties": "engine;brakes"},
    ])
    assert set(find_eligible_garages(garages, "brakes")["garage_id"]) == {"A", "C"}
    assert set(rank_baseline(garages, "ac", *WEST_BAY)["garage_id"]) == {"B"}
    assert set(rank_multi_factor(garages, "ac", *WEST_BAY, budget_qar=500)["garage_id"]) == {"B"}


def test_vehicle_type_eligibility():
    garages = make_garages([
        {"garage_id": "A", "vehicle_types": "suv;pickup"},
        {"garage_id": "B", "vehicle_types": "sedan;luxury"},
    ])
    assert set(find_eligible_garages(garages, "brakes", "pickup")["garage_id"]) == {"A"}


def test_no_eligible_garages_returns_empty_result():
    garages = make_garages([{"garage_id": "A", "specialties": "brakes"}])
    assert rank_multi_factor(garages, "transmission", *WEST_BAY, budget_qar=500).empty
    assert rank_baseline(garages, "transmission", *WEST_BAY).empty


# --- Price competitiveness -------------------------------------------------

def test_price_score_rewards_cheaper_and_penalises_over_budget():
    budget = 1000
    assert price_score(400, budget) > price_score(800, budget) > price_score(1000, budget)
    assert price_score(1000, budget) == pytest.approx(0.5)      # exactly at budget
    assert price_score(1200, budget) < 0.5                      # over budget
    assert price_score(1500, budget) == 0.0                     # 50% over budget
    assert price_score(3000, budget) == 0.0


def test_price_score_is_continuous_at_budget():
    assert price_score(999.99, 1000) == pytest.approx(price_score(1000.01, 1000), abs=1e-4)


def test_over_budget_garage_ranks_below_identical_cheaper_garage():
    garages = make_garages([
        {"garage_id": "EXPENSIVE", "estimated_price_qar": 900},
        {"garage_id": "CHEAP", "estimated_price_qar": 400},
    ])
    ranked = rank_multi_factor(garages, "brakes", *WEST_BAY, budget_qar=500)
    assert list(ranked["garage_id"]) == ["CHEAP", "EXPENSIVE"]


# --- Missing / invalid data ------------------------------------------------

def test_scoring_functions_handle_missing_values():
    nan = float("nan")
    assert price_score(nan, 500) == 0.0
    assert price_score(500, 0) == 0.0
    assert distance_score(nan) == 0.0
    assert availability_score(None) == 0.0
    assert availability_score("maybe") == 0.0
    assert reliability_score(nan, nan) == 0.0
    assert reliability_score(nan, 1.0) == pytest.approx(0.4)
    assert response_speed_score(None) == 0.0


def test_cleaning_drops_unmatchable_rows_and_nullifies_invalid_values():
    raw = pd.DataFrame([
        {"garage_id": "OK", "garage_name": "Ok", "specialties": "brakes", "latitude": 25.3, "longitude": 51.5,
         "estimated_price_qar": "abc", "customer_rating": 9, "job_completion_rate": 1.5,
         "availability": "Sometimes", "avg_response_minutes": -3},
        {"garage_id": "NO_COORDS", "garage_name": "x", "specialties": "brakes", "latitude": None, "longitude": 51.5},
        {"garage_id": "BAD_COORDS", "garage_name": "x", "specialties": "brakes", "latitude": 200, "longitude": 51.5},
        {"garage_id": "NO_SPECIALTIES", "garage_name": "x", "specialties": "", "latitude": 25.3, "longitude": 51.5},
    ])
    cleaned = clean_garage_data(raw)
    assert list(cleaned["garage_id"]) == ["OK"]
    garage = cleaned.iloc[0]
    assert math.isnan(garage["estimated_price_qar"])
    assert math.isnan(garage["customer_rating"])
    assert math.isnan(garage["job_completion_rate"])
    assert math.isnan(garage["avg_response_minutes"])
    assert garage["availability"] == "unknown"


def test_garage_with_missing_data_still_ranks_without_errors():
    garages = make_garages([
        {"garage_id": "FULL"},
        {"garage_id": "SPARSE", "estimated_price_qar": None, "customer_rating": None,
         "job_completion_rate": None, "availability": None, "avg_response_minutes": None},
    ])
    ranked = rank_multi_factor(garages, "brakes", *WEST_BAY, budget_qar=600)
    assert list(ranked["garage_id"]) == ["FULL", "SPARSE"]
    assert ranked["explanation"].str.len().min() > 0


# --- Deterministic ranking -------------------------------------------------

def test_identical_scores_are_ordered_by_garage_id():
    # Same location and attributes -> identical scores and distances; garage_id decides.
    garages = make_garages([{"garage_id": "G3"}, {"garage_id": "G1"}, {"garage_id": "G2"}])
    for _ in range(3):
        ranked = rank_multi_factor(garages, "brakes", *WEST_BAY, budget_qar=600)
        assert list(ranked["garage_id"]) == ["G1", "G2", "G3"]
        baseline = rank_baseline(garages, "brakes", *WEST_BAY)
        assert list(baseline["garage_id"]) == ["G1", "G2", "G3"]


def test_equal_scores_prefer_the_closer_garage():
    # Both garages are beyond MAX_DISTANCE_KM, so both get distance score 0 and identical totals.
    # "A_FAR" has the smaller ID but is further away; the closer "B_NEAR" must still win the tie.
    garages = make_garages([
        {"garage_id": "A_FAR", "latitude": WEST_BAY[0] + 0.45},   # ~50 km
        {"garage_id": "B_NEAR", "latitude": WEST_BAY[0] + 0.35},  # ~39 km
    ])
    ranked = rank_multi_factor(garages, "brakes", *WEST_BAY, budget_qar=600)
    assert ranked.iloc[0]["final_score"] == ranked.iloc[1]["final_score"]
    assert list(ranked["garage_id"]) == ["B_NEAR", "A_FAR"]


def test_ranking_is_repeatable_on_real_dataset():
    garages = load_garages()
    first = rank_multi_factor(garages, "engine", *WEST_BAY, budget_qar=800, top_n=None)
    second = rank_multi_factor(garages.sample(frac=1, random_state=7), "engine", *WEST_BAY, budget_qar=800, top_n=None)
    assert list(first["garage_id"]) == list(second["garage_id"])
