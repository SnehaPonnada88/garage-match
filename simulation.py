"""Customer simulator for the Evaluation Lab.

EVERYTHING HERE IS SIMULATED. There is no real marketplace data yet, so we invent customers
whose behaviour we control, log what they "do", and check whether our learning and
evaluation methods can recover the truth we planted. This proves the METHOD works;
it says nothing about how real Doha customers behave.

Simulated customer model (a standard "position-biased multinomial logit"):
  1. Each customer secretly judges garages with TRUE_WEIGHTS over the same six factor
     scores the ranking uses:          true_score = Σ TRUE_WEIGHTS_f · score_f     (0–1)
  2. Customers do not look at every position equally. They examine position p with
     probability POSITION_EXAMINE[p] (top results get more attention).
  3. Each shown garage's pull is      examine[p] · exp(CHOICE_SHARPNESS · true_score)
     and "book nothing" has pull       exp(CHOICE_SHARPNESS · NO_BOOKING_SCORE)
  4. The customer picks one option at random in proportion to its pull.
"""

import numpy as np
import pandas as pd

from data import CUSTOMER_LOCATIONS, REPAIR_TYPES, VEHICLE_TYPES
from ranking import WEIGHTS, add_distances, find_eligible_garages, price_score, score_garage

FACTORS: list[str] = list(WEIGHTS)

# ---------------------------------------------------------------------------
# SIMULATION SETTINGS - the hidden "truth" the learning step should rediscover.
# ---------------------------------------------------------------------------

# Deliberately different from the hand-tuned WEIGHTS: simulated customers care much more
# about reliability and availability, and less about distance and specialty.
TRUE_WEIGHTS: dict[str, float] = {
    "expertise": 0.15,
    "price": 0.15,
    "distance": 0.10,
    "availability": 0.20,
    "reliability": 0.30,
    "response_speed": 0.10,
}

# Chance that a customer actually looks at the garage shown in position 1, 2, 3, 4, 5.
POSITION_EXAMINE = np.array([1.0, 0.7, 0.5, 0.35, 0.25])
TOP_K = len(POSITION_EXAMINE)

# How strongly customers prefer better garages (higher = more decisive, less random).
CHOICE_SHARPNESS = 8.0

# A garage must beat this true score to be more attractive than booking nothing.
NO_BOOKING_SCORE = 0.6

BUDGET_OPTIONS_QAR: list[int] = list(range(300, 1600, 100))


def weights_to_vector(weights: dict[str, float]) -> np.ndarray:
    """Dictionary of weights -> array in FACTORS order."""
    return np.array([weights[factor] for factor in FACTORS], dtype=float)


# ---------------------------------------------------------------------------
# Requests and their pre-computed factor scores ("cases")
# ---------------------------------------------------------------------------

def generate_requests(count: int, seed: int) -> list[dict]:
    """Random repair requests drawn uniformly from the app's own options."""
    rng = np.random.default_rng(seed)
    locations = list(CUSTOMER_LOCATIONS)
    vehicles = list(VEHICLE_TYPES.values())
    requests = []
    for _ in range(count):
        requests.append({
            "location": locations[rng.integers(len(locations))],
            "repair_type": REPAIR_TYPES[rng.integers(len(REPAIR_TYPES))],
            "vehicle_type": vehicles[rng.integers(len(vehicles))],
            "budget_qar": float(BUDGET_OPTIONS_QAR[rng.integers(len(BUDGET_OPTIONS_QAR))]),
        })
    return requests


def build_cases(garages: pd.DataFrame, requests: list[dict]) -> list[dict]:
    """Turn each request into a 'case': its eligible garages and their six factor scores.

    Factor scores are computed with the exact same functions as the live ranking (score_garage),
    so the simulation can never drift from the app. Requests with no eligible garage are skipped.
    Eligibility and distance depend only on (location, repair, vehicle), so they are cached.
    """
    id_order = {garage_id: position for position, garage_id in enumerate(sorted(garages["garage_id"]))}
    price_column = FACTORS.index("price")
    cache: dict[tuple, dict | None] = {}
    cases = []

    for request in requests:
        key = (request["location"], request["repair_type"], request["vehicle_type"])
        if key not in cache:
            customer_lat, customer_lon = CUSTOMER_LOCATIONS[request["location"]]
            eligible = find_eligible_garages(garages, request["repair_type"], request["vehicle_type"])
            if eligible.empty:
                cache[key] = None
            else:
                eligible = add_distances(eligible, customer_lat, customer_lon)
                # Budget only affects the price score, which is recomputed per request below.
                feature_rows = [
                    [score_garage(garage, request["repair_type"], 1.0)[factor] for factor in FACTORS]
                    for _, garage in eligible.iterrows()
                ]
                cache[key] = {
                    "garage_ids": eligible["garage_id"].to_numpy(),
                    "id_rank": np.array([id_order[g] for g in eligible["garage_id"]]),
                    "distance_km": eligible["distance_km"].to_numpy(dtype=float),
                    "price_qar": eligible["estimated_price_qar"].to_numpy(dtype=float),
                    "completion_rate": eligible["job_completion_rate"].fillna(0).to_numpy(dtype=float),
                    "base_features": np.array(feature_rows, dtype=float),
                }
        base = cache[key]
        if base is None:
            continue

        features = base["base_features"].copy()
        features[:, price_column] = [price_score(price, request["budget_qar"]) for price in base["price_qar"]]
        cases.append({
            "request": request,
            "garage_ids": base["garage_ids"],
            "id_rank": base["id_rank"],
            "distance_km": base["distance_km"],
            "price_qar": base["price_qar"],
            "completion_rate": base["completion_rate"],
            "features": features,
        })
    return cases


# ---------------------------------------------------------------------------
# Fast rankers over pre-computed cases (same ordering rules as ranking.py)
# ---------------------------------------------------------------------------

def order_by_score(case: dict, scores: np.ndarray) -> np.ndarray:
    """Indices sorted by score ↓, then distance ↑, then garage_id ↑ (identical tie rules to the app)."""
    rounded = np.round(scores, 6)
    # np.lexsort sorts by the LAST key first.
    return np.lexsort((case["id_rank"], case["distance_km"], -rounded))


def rank_case_by_weights(case: dict, weights: dict[str, float], top_k: int = TOP_K) -> np.ndarray:
    """Multi-factor ranking of one case with any weight set. Returns indices of the top garages."""
    scores = 100 * case["features"] @ weights_to_vector(weights)
    return order_by_score(case, scores)[:top_k]


def rank_case_by_distance(case: dict, top_k: int = TOP_K) -> np.ndarray:
    """Baseline ranking of one case: nearest first, ties by garage_id."""
    return np.lexsort((case["id_rank"], case["distance_km"]))[:top_k]


# ---------------------------------------------------------------------------
# Simulated customer behaviour
# ---------------------------------------------------------------------------

def true_scores(case: dict) -> np.ndarray:
    """How good each eligible garage really is to the simulated customer (0–1)."""
    return case["features"] @ weights_to_vector(TRUE_WEIGHTS)


def choice_probabilities(case: dict, shown: np.ndarray) -> tuple[np.ndarray, float]:
    """Probability of booking each shown garage, and of booking nothing.

    P(garage at position p) = examine[p] · e^(s · true_score) / (e^(s · no_booking) + Σ pulls)
    """
    pulls = POSITION_EXAMINE[: len(shown)] * np.exp(CHOICE_SHARPNESS * true_scores(case)[shown])
    no_booking_pull = np.exp(CHOICE_SHARPNESS * NO_BOOKING_SCORE)
    total = no_booking_pull + pulls.sum()
    return pulls / total, no_booking_pull / total


def simulate_feedback_logs(cases: list[dict], logging_weights: dict[str, float], seed: int) -> list[dict]:
    """Pretend the live app ranked every case with `logging_weights` and record what customers did.

    Each log row is what a real system should store: the factor scores of every garage shown,
    their positions, and which position was booked (-1 = no booking).
    """
    rng = np.random.default_rng(seed)
    logs = []
    for case in cases:
        shown = rank_case_by_weights(case, logging_weights)
        booking_probs, no_booking_prob = choice_probabilities(case, shown)
        options = np.append(booking_probs, no_booking_prob)
        picked = rng.choice(len(options), p=options / options.sum())
        logs.append({
            "shown_features": case["features"][shown],
            "booked_position": int(picked) if picked < len(shown) else -1,
        })
    return logs
