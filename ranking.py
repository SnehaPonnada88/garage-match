"""GarageMatch ranking algorithms.

Two independent algorithms live here:

1. rank_baseline      - eligible garages ordered purely by distance.
2. rank_multi_factor  - eligible garages ordered by a weighted, explainable score.

Every factor score is a plain function that returns a value in [0, 1],
so each one can be read, tested and tuned on its own.
"""

import math

import pandas as pd

# ---------------------------------------------------------------------------
# CONFIGURATION - change these values to experiment with the ranking.
# ---------------------------------------------------------------------------

# Factor weights for the multi-factor algorithm. They must add up to 1.0.
WEIGHTS: dict[str, float] = {
    "expertise": 0.25,
    "price": 0.20,
    "distance": 0.20,
    "availability": 0.15,
    "reliability": 0.10,
    "response_speed": 0.10,
}

# Expertise: a core specialty is the garage's main trade; "supported" means it does the job too.
CORE_SPECIALTY_SCORE = 1.0
SUPPORTED_SPECIALTY_SCORE = 0.6

# Price: a garage priced at budget * (1 + OVER_BUDGET_TOLERANCE) or more scores 0.
OVER_BUDGET_TOLERANCE = 0.5

# Distance: score falls linearly from 1 at 0 km to 0 at MAX_DISTANCE_KM (roughly the width of Doha).
MAX_DISTANCE_KM = 30.0

# Availability status -> score. Anything else (missing / unknown) scores 0.
AVAILABILITY_SCORES: dict[str, float] = {
    "available": 1.0,
    "limited": 0.5,
    "unavailable": 0.0,
}

# Reliability blends the customer rating and the job completion rate.
RATING_SHARE = 0.6
COMPLETION_SHARE = 0.4
# Completion rates at or below this floor score 0; 100% scores 1. Without a floor, real-world
# completion rates (mostly 75–98%) would all look nearly identical.
MIN_COMPLETION_RATE = 0.5

# Response speed: <= FAST minutes scores 1, >= SLOW minutes scores 0, linear in between.
FAST_RESPONSE_MINUTES = 10.0
SLOW_RESPONSE_MINUTES = 120.0

TOP_N = 5

# Thresholds used only to choose wording in explanations (they do not change any score).
STRENGTH_THRESHOLD = 0.75   # factor score >= this is mentioned as a strength
WEAKNESS_THRESHOLD = 0.6    # factor score <  this is mentioned as a weakness

FACTOR_LABELS: dict[str, str] = {
    "expertise": "Repair expertise",
    "price": "Price competitiveness",
    "distance": "Distance",
    "availability": "Availability",
    "reliability": "Reliability",
    "response_speed": "Response speed",
}

EARTH_RADIUS_KM = 6371.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_missing(value: object) -> bool:
    """True for None, NaN and anything that is not a real number."""
    if value is None:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def clamp01(value: float) -> float:
    """Keep a score inside [0, 1]."""
    return max(0.0, min(1.0, value))


def validate_weights(weights: dict[str, float]) -> None:
    """Fail loudly if the weights are misconfigured."""
    if set(weights) != set(FACTOR_LABELS):
        raise ValueError(f"Weights must contain exactly these factors: {sorted(FACTOR_LABELS)}")
    if any(weight < 0 for weight in weights.values()):
        raise ValueError("Weights cannot be negative.")
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9):
        raise ValueError(f"Weights must add up to 1.0, got {sum(weights.values()):.4f}")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in kilometres (Haversine formula).

    a = sin²(Δφ/2) + cos φ1 · cos φ2 · sin²(Δλ/2)
    d = 2R · atan2(√a, √(1−a))
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = math.sin(delta_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ---------------------------------------------------------------------------
# Eligibility (shared by both algorithms so the comparison is fair)
# ---------------------------------------------------------------------------

def find_eligible_garages(garages: pd.DataFrame, repair_type: str, vehicle_type: str | None = None) -> pd.DataFrame:
    """Keep only garages that perform the requested repair (and service the vehicle type, if given)."""
    repair_type = repair_type.strip().lower()
    supports_repair = garages["specialties"].apply(lambda specialties: repair_type in specialties)
    eligible = garages[supports_repair]

    if vehicle_type:
        vehicle_type = vehicle_type.strip().lower()
        # A garage with no vehicle types listed is assumed to service all vehicles.
        services_vehicle = eligible["vehicle_types"].apply(lambda types: len(types) == 0 or vehicle_type in types)
        eligible = eligible[services_vehicle]

    return eligible.copy()


def add_distances(garages: pd.DataFrame, customer_lat: float, customer_lon: float) -> pd.DataFrame:
    """Return a copy with a distance_km column (customer -> garage)."""
    with_distance = garages.copy()
    with_distance["distance_km"] = [
        haversine_km(customer_lat, customer_lon, lat, lon)
        for lat, lon in zip(with_distance["latitude"], with_distance["longitude"])
    ]
    return with_distance


# ---------------------------------------------------------------------------
# Algorithm 1 - Baseline: nearest eligible garage first
# ---------------------------------------------------------------------------

def rank_baseline(
    garages: pd.DataFrame,
    repair_type: str,
    customer_lat: float,
    customer_lon: float,
    vehicle_type: str | None = None,
    top_n: int | None = TOP_N,
) -> pd.DataFrame:
    """Rank eligible garages by distance only. Ties are broken by garage_id for determinism."""
    eligible = find_eligible_garages(garages, repair_type, vehicle_type)
    eligible = add_distances(eligible, customer_lat, customer_lon)

    ranked = eligible.sort_values(["distance_km", "garage_id"], ascending=[True, True]).reset_index(drop=True)
    ranked["rank"] = ranked.index + 1
    ranked["explanation"] = [
        f"Ranked #{rank} by the baseline because it is the "
        + ("closest" if rank == 1 else f"{ordinal(rank)}-closest")
        + f" garage offering {repair_type} repairs ({distance:.1f} km). Price, availability and quality are ignored."
        for rank, distance in zip(ranked["rank"], ranked["distance_km"])
    ]
    if top_n is not None:
        ranked = ranked.head(top_n)
    return ranked


def ordinal(number: int) -> str:
    """1 -> '1st', 2 -> '2nd', 3 -> '3rd', 4 -> '4th'."""
    if 10 <= number % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


# ---------------------------------------------------------------------------
# Algorithm 2 - Multi-factor: individual factor scores, each in [0, 1]
# ---------------------------------------------------------------------------

def expertise_score(repair_type: str, specialties: list[str], core_specialties: list[str]) -> float:
    """1.0 if the repair is a core specialty, 0.6 if merely supported, 0 if not offered."""
    repair_type = repair_type.strip().lower()
    if repair_type in core_specialties:
        return CORE_SPECIALTY_SCORE
    if repair_type in specialties:
        return SUPPORTED_SPECIALTY_SCORE
    return 0.0


def price_score(price_qar: float, budget_qar: float) -> float:
    """Score a garage's price against the customer's budget.

    Within budget:  score = 1 − 0.5 · (price / budget)          -> 1.0 (free) down to 0.5 (exactly at budget)
    Over budget:    score = 0.5 · (1 − overrun / (tolerance · budget)) -> 0.5 at budget down to 0 at +50%
    The curve is continuous at the budget, and cheaper is always at least as good.
    """
    if is_missing(price_qar) or is_missing(budget_qar) or price_qar <= 0 or budget_qar <= 0:
        return 0.0
    if price_qar <= budget_qar:
        return clamp01(1.0 - 0.5 * (price_qar / budget_qar))
    overrun = price_qar - budget_qar
    return clamp01(0.5 * (1.0 - overrun / (OVER_BUDGET_TOLERANCE * budget_qar)))


def distance_score(distance_km: float) -> float:
    """Linear decay: 1 at 0 km, 0 at MAX_DISTANCE_KM or further."""
    if is_missing(distance_km) or distance_km < 0:
        return 0.0
    return clamp01(1.0 - distance_km / MAX_DISTANCE_KM)


def availability_score(availability: str) -> float:
    """available = 1.0, limited = 0.5, unavailable / unknown = 0.0."""
    if not isinstance(availability, str):
        return 0.0
    return AVAILABILITY_SCORES.get(availability.strip().lower(), 0.0)


def reliability_score(customer_rating: float, completion_rate: float) -> float:
    """0.6 · normalised rating + 0.4 · normalised completion rate.

    Rating:     1–5 stars mapped to 0–1 via (rating − 1) / 4.
    Completion: (rate − 0.5) / 0.5, so 50% or less -> 0 and 100% -> 1.
    A missing component contributes 0, so missing data never inflates the score.
    """
    rating_part = 0.0 if is_missing(customer_rating) else clamp01((customer_rating - 1.0) / 4.0)
    completion_part = 0.0
    if not is_missing(completion_rate):
        completion_part = clamp01((completion_rate - MIN_COMPLETION_RATE) / (1.0 - MIN_COMPLETION_RATE))
    return RATING_SHARE * rating_part + COMPLETION_SHARE * completion_part


def response_speed_score(response_minutes: float) -> float:
    """1 at <= 10 min, 0 at >= 120 min, linear in between."""
    if is_missing(response_minutes) or response_minutes < 0:
        return 0.0
    span = SLOW_RESPONSE_MINUTES - FAST_RESPONSE_MINUTES
    return clamp01(1.0 - (response_minutes - FAST_RESPONSE_MINUTES) / span)


def score_garage(garage: pd.Series, repair_type: str, budget_qar: float) -> dict[str, float]:
    """All six factor scores (0–1) for one garage. Expects a distance_km field."""
    return {
        "expertise": expertise_score(repair_type, garage["specialties"], garage["core_specialties"]),
        "price": price_score(garage["estimated_price_qar"], budget_qar),
        "distance": distance_score(garage["distance_km"]),
        "availability": availability_score(garage["availability"]),
        "reliability": reliability_score(garage["customer_rating"], garage["job_completion_rate"]),
        "response_speed": response_speed_score(garage["avg_response_minutes"]),
    }


def compute_final_score(factor_scores: dict[str, float], weights: dict[str, float] = WEIGHTS) -> float:
    """Weighted sum of factor scores. Because scores are in [0, 1] and weights sum to 1, so is the result."""
    return sum(weights[factor] * factor_scores[factor] for factor in weights)


def rank_multi_factor(
    garages: pd.DataFrame,
    repair_type: str,
    customer_lat: float,
    customer_lon: float,
    budget_qar: float,
    vehicle_type: str | None = None,
    weights: dict[str, float] = WEIGHTS,
    top_n: int | None = TOP_N,
) -> pd.DataFrame:
    """Rank eligible garages by weighted multi-factor score (highest first).

    Output columns added per garage:
      score_<factor>         factor score in [0, 1]
      contribution_<factor>  weight · score, in points out of 100
      final_score            sum of contributions, 0–100
      rank, explanation

    Ties: scores are rounded to 6 decimals (removes floating-point noise), then ties are broken by
    shorter distance, then by garage_id, so the same input always produces the same order.
    """
    validate_weights(weights)
    eligible = find_eligible_garages(garages, repair_type, vehicle_type)
    eligible = add_distances(eligible, customer_lat, customer_lon)

    factor_rows = [score_garage(garage, repair_type, budget_qar) for _, garage in eligible.iterrows()]
    for factor in weights:
        eligible[f"score_{factor}"] = [scores[factor] for scores in factor_rows]
        eligible[f"contribution_{factor}"] = [100 * weights[factor] * scores[factor] for scores in factor_rows]
    eligible["final_score"] = [round(100 * compute_final_score(scores, weights), 6) for scores in factor_rows]

    ranked = eligible.sort_values(
        ["final_score", "distance_km", "garage_id"], ascending=[False, True, True]
    ).reset_index(drop=True)
    ranked["rank"] = ranked.index + 1
    ranked["explanation"] = [
        explain_multi_factor(garage, repair_type, budget_qar, weights) for _, garage in ranked.iterrows()
    ]
    if top_n is not None:
        ranked = ranked.head(top_n)
    return ranked


# ---------------------------------------------------------------------------
# Explanations - generated from the computed scores, never hardcoded per garage
# ---------------------------------------------------------------------------

def describe_factor(factor: str, garage: pd.Series, repair_type: str, budget_qar: float) -> str:
    """A short, factual phrase for one factor, using the garage's actual values."""
    score = garage[f"score_{factor}"]

    if factor == "expertise":
        if score >= CORE_SPECIALTY_SCORE:
            return f"lists {repair_type} as a core specialty"
        return f"offers {repair_type} repairs but not as a core specialty"

    if factor == "price":
        price = garage["estimated_price_qar"]
        if is_missing(price):
            return "has no price estimate"
        if score >= STRENGTH_THRESHOLD:
            return f"is competitively priced (QAR {price:,.0f} against a QAR {budget_qar:,.0f} budget)"
        if price <= budget_qar:
            return f"is priced near the top of the budget (QAR {price:,.0f} of QAR {budget_qar:,.0f})"
        return f"exceeds the budget by QAR {price - budget_qar:,.0f} (QAR {price:,.0f})"

    if factor == "distance":
        distance = garage["distance_km"]
        if score >= STRENGTH_THRESHOLD:
            return f"is close by ({distance:.1f} km)"
        return f"is relatively far away ({distance:.1f} km)"

    if factor == "availability":
        status = garage["availability"]
        if status == "available":
            return "has availability now"
        if status == "limited":
            return "has only limited availability"
        if status == "unavailable":
            return "is currently unavailable"
        return "has unknown availability"

    if factor == "reliability":
        rating = garage["customer_rating"]
        completion = garage["job_completion_rate"]
        rating_text = "no rating" if is_missing(rating) else f"{rating:.1f}★"
        completion_text = "unknown completion rate" if is_missing(completion) else f"{completion:.0%} job completion"
        quality = "a strong" if score >= STRENGTH_THRESHOLD else "a weaker"
        return f"has {quality} track record ({rating_text}, {completion_text})"

    if factor == "response_speed":
        minutes = garage["avg_response_minutes"]
        if is_missing(minutes):
            return "has an unknown response time"
        speed = "responds quickly" if score >= STRENGTH_THRESHOLD else "responds slowly"
        return f"{speed} (~{minutes:.0f} min)"

    raise ValueError(f"Unknown factor: {factor}")


def join_phrases(phrases: list[str]) -> str:
    """['a', 'b', 'c'] -> 'a, b and c'."""
    if len(phrases) <= 1:
        return "".join(phrases)
    return ", ".join(phrases[:-1]) + " and " + phrases[-1]


def explain_multi_factor(garage: pd.Series, repair_type: str, budget_qar: float, weights: dict[str, float]) -> str:
    """Build the explanation from the garage's strongest and weakest factor scores.

    Strengths (score >= 0.75) are listed in order of how many points they contributed;
    weaknesses (score < 0.6) are listed in order of how many points they cost.
    """
    factors = list(weights)
    strengths = [f for f in factors if garage[f"score_{f}"] >= STRENGTH_THRESHOLD and weights[f] > 0]
    weaknesses = [f for f in factors if garage[f"score_{f}"] < WEAKNESS_THRESHOLD and weights[f] > 0]

    strengths.sort(key=lambda f: garage[f"contribution_{f}"], reverse=True)
    # Points lost on a factor = weight · (1 − score) · 100
    weaknesses.sort(key=lambda f: weights[f] * (1 - garage[f"score_{f}"]), reverse=True)

    header = f"Ranked #{garage['rank']} ({garage['final_score']:.1f}/100)"
    if strengths:
        text = f"{header} because it " + join_phrases(
            [describe_factor(f, garage, repair_type, budget_qar) for f in strengths]
        ) + "."
    else:
        text = f"{header} with a middling profile: no single factor stands out."
    if weaknesses:
        text += " Held back because it " + join_phrases(
            [describe_factor(f, garage, repair_type, budget_qar) for f in weaknesses]
        ) + "."
    return text


# ---------------------------------------------------------------------------
# Comparison of the two rankings
# ---------------------------------------------------------------------------

def compare_rankings(baseline_full: pd.DataFrame, improved_full: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """Side-by-side table of the top N of each algorithm.

    Both inputs should be full rankings (top_n=None) so we can report where a garage
    sits in the *other* ranking even when it falls outside that ranking's top N.
    """
    baseline_position = dict(zip(baseline_full["garage_id"], baseline_full["rank"]))
    improved_position = dict(zip(improved_full["garage_id"], improved_full["rank"]))
    baseline_top = baseline_full.head(top_n).reset_index(drop=True)
    improved_top = improved_full.head(top_n).reset_index(drop=True)

    rows = []
    for position in range(max(len(baseline_top), len(improved_top))):
        row: dict[str, object] = {"Rank": position + 1}

        if position < len(baseline_top):
            garage = baseline_top.loc[position]
            row["Baseline (distance only)"] = garage["garage_name"]
            row["Baseline distance (km)"] = round(garage["distance_km"], 1)
            row["Its multi-factor rank"] = improved_position.get(garage["garage_id"])
        else:
            row["Baseline (distance only)"] = "-"
            row["Baseline distance (km)"] = None
            row["Its multi-factor rank"] = None

        if position < len(improved_top):
            garage = improved_top.loc[position]
            row["Multi-factor"] = garage["garage_name"]
            row["Multi-factor score"] = round(garage["final_score"], 1)
            row["Its baseline rank"] = baseline_position.get(garage["garage_id"])
        else:
            row["Multi-factor"] = "-"
            row["Multi-factor score"] = None
            row["Its baseline rank"] = None

        rows.append(row)
    return pd.DataFrame(rows)
