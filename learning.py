"""Learning from feedback, and rating confidence.

1. fit_choice_model  - learn how much customers value each factor from logged bookings.
2. bayesian_rating   - stop garages with very few reviews from out-ranking well-proven ones.

Both stay explainable: the learned result is still six readable weights that sum to 1,
plugged into the same weighted score the app already uses.
"""

import numpy as np
import pandas as pd

from simulation import FACTORS, POSITION_EXAMINE, TOP_K

# ---------------------------------------------------------------------------
# 1. Learning weights from bookings
# ---------------------------------------------------------------------------

def fit_choice_model(
    logs: list[dict],
    correct_position_bias: bool = True,
    iterations: int = 400,
    learning_rate: float = 5.0,
) -> tuple[np.ndarray, float]:
    """Fit a multinomial-logit choice model to logged bookings by gradient ascent.

    Model:  P(book garage i) = e^(θ·x_i + offset_i) / (e^c + Σ_j e^(θ·x_j + offset_j))
            P(book nothing)  = e^c / (same denominator)
      x_i      = the six factor scores of the garage shown at position i
      θ        = how much customers value each factor (what we learn)
      c        = attractiveness of booking nothing (also learned)
      offset_i = log(chance position i is looked at) when correcting for position bias, else 0.

    Without the offset, the model wrongly credits the garage's features for clicks that really
    came from being shown at the top, so it drifts back towards whatever weights ranked the list.
    The position chances would come from a small randomised experiment in a real system;
    here we use the simulator's known values.

    Returns (θ, c).
    """
    count = len(logs)
    features = np.zeros((count, TOP_K, len(FACTORS)))
    shown_mask = np.zeros((count, TOP_K), dtype=bool)
    booked = np.full(count, TOP_K)  # index TOP_K stands for "booked nothing"
    for row, log in enumerate(logs):
        shown_count = len(log["shown_features"])
        features[row, :shown_count] = log["shown_features"]
        shown_mask[row, :shown_count] = True
        if log["booked_position"] >= 0:
            booked[row] = log["booked_position"]

    offsets = np.log(POSITION_EXAMINE) if correct_position_bias else np.zeros(TOP_K)
    booked_one_hot = np.zeros((count, TOP_K + 1))
    booked_one_hot[np.arange(count), booked] = 1.0

    theta = np.zeros(len(FACTORS))
    no_booking_logit = 0.0
    for _ in range(iterations):
        garage_logits = features @ theta + offsets
        garage_logits = np.where(shown_mask, garage_logits, -np.inf)
        all_logits = np.concatenate([garage_logits, np.full((count, 1), no_booking_logit)], axis=1)
        all_logits -= all_logits.max(axis=1, keepdims=True)  # numerical stability
        probabilities = np.exp(all_logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)

        # Gradient of the average log-likelihood: observed minus expected.
        residual = booked_one_hot - probabilities
        theta_gradient = np.einsum("nk,nkf->f", residual[:, :TOP_K], features) / count
        no_booking_gradient = residual[:, TOP_K].mean()

        theta += learning_rate * theta_gradient
        no_booking_logit += learning_rate * no_booking_gradient

    return theta, float(no_booking_logit)


def weights_from_theta(theta: np.ndarray) -> dict[str, float]:
    """Convert learned θ into app weights: negative values become 0, then rescale to sum to 1."""
    positive = np.clip(theta, 0, None)
    if positive.sum() == 0:
        return {factor: 1 / len(FACTORS) for factor in FACTORS}
    normalised = positive / positive.sum()
    return {factor: float(value) for factor, value in zip(FACTORS, normalised)}


# ---------------------------------------------------------------------------
# 2. Bayesian ratings (rating confidence)
# ---------------------------------------------------------------------------

# Every garage is treated as if it also had this many "pretend" reviews at the marketplace average.
PRIOR_REVIEW_COUNT = 20


def bayesian_rating(rating: float, review_count: float, prior_mean: float, prior_count: float = PRIOR_REVIEW_COUNT) -> float:
    """Shrink a rating towards the marketplace average when it rests on few reviews.

    adjusted = (n · rating + m · prior_mean) / (n + m)
    3 reviews at 5.0★ with m = 20 and a 4.0★ average -> 4.13★; 500 reviews at 4.8★ -> 4.77★.
    A missing rating stays missing (scored 0 by the app); a missing review count is treated as 0.
    """
    if pd.isna(rating):
        return float("nan")
    reviews = 0.0 if pd.isna(review_count) else max(0.0, float(review_count))
    return (reviews * rating + prior_count * prior_mean) / (reviews + prior_count)


def apply_bayesian_ratings(garages: pd.DataFrame, prior_count: float = PRIOR_REVIEW_COUNT) -> pd.DataFrame:
    """Copy of the garages with customer_rating replaced by the confidence-adjusted rating.

    The original value is kept in raw_rating so the change can be shown side by side.
    """
    adjusted = garages.copy()
    prior_mean = float(garages["customer_rating"].mean())
    adjusted["raw_rating"] = garages["customer_rating"]
    adjusted["customer_rating"] = [
        bayesian_rating(rating, reviews, prior_mean, prior_count)
        for rating, reviews in zip(garages["customer_rating"], garages["review_count"])
    ]
    return adjusted
