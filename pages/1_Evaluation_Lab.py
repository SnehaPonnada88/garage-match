"""GarageMatch - Evaluation Lab (simulated feedback, offline evaluation, fairness trade-off, rating confidence)."""

import numpy as np
import pandas as pd
import streamlit as st

from data import CUSTOMER_LOCATIONS, REPAIR_TYPES, VEHICLE_TYPES, load_garages
from evaluation import evaluate_policy, tradeoff_sweep
from learning import PRIOR_REVIEW_COUNT, apply_bayesian_ratings, fit_choice_model, weights_from_theta
from ranking import FACTOR_LABELS, WEIGHTS, rank_multi_factor
from simulation import (
    CHOICE_SHARPNESS,
    NO_BOOKING_SCORE,
    POSITION_EXAMINE,
    TRUE_WEIGHTS,
    build_cases,
    generate_requests,
    rank_case_by_distance,
    rank_case_by_weights,
    simulate_feedback_logs,
)

TEST_REQUESTS = 2000
FAIRNESS_STRENGTHS = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
RATE_COLUMNS = ["Booking rate", "Top-1 booking", "Completed jobs", "Over-budget shown", "Busiest-3 share"]


@st.cache_data
def get_garages() -> pd.DataFrame:
    return load_garages()


@st.cache_data(show_spinner="Simulating customers, learning weights and evaluating…")
def run_lab(training_requests: int, seed: int) -> dict:
    """Simulate logs from the live (hand-tuned) ranking, learn weights, evaluate on unseen requests."""
    garages = get_garages()
    all_ids = sorted(garages["garage_id"])

    # 1. Training data: what the live app would have logged.
    training_cases = build_cases(garages, generate_requests(training_requests, seed))
    logs = simulate_feedback_logs(training_cases, WEIGHTS, seed + 1)
    booking_share = float(np.mean([log["booked_position"] >= 0 for log in logs]))

    # 2. Learn weights twice: ignoring and correcting for position bias.
    naive_weights = weights_from_theta(fit_choice_model(logs, correct_position_bias=False)[0])
    corrected_weights = weights_from_theta(fit_choice_model(logs, correct_position_bias=True)[0])

    # 3. Evaluate every policy on fresh requests the learner never saw.
    test_cases = build_cases(garages, generate_requests(TEST_REQUESTS, seed + 1000))
    policies = {
        "Baseline (distance only)": lambda case, load: rank_case_by_distance(case),
        "Hand-tuned weights (live app)": lambda case, load: rank_case_by_weights(case, WEIGHTS),
        "Learned, naive": lambda case, load: rank_case_by_weights(case, naive_weights),
        "Learned, position-corrected": lambda case, load: rank_case_by_weights(case, corrected_weights),
        "Hidden truth (upper bound)": lambda case, load: rank_case_by_weights(case, TRUE_WEIGHTS),
    }
    evaluation = pd.DataFrame({name: evaluate_policy(test_cases, policy, all_ids) for name, policy in policies.items()}).T

    # 4. Quality vs fairness, on top of the best learned weights.
    sweep = tradeoff_sweep(test_cases, corrected_weights, FAIRNESS_STRENGTHS, all_ids)

    return {
        "logged_requests": len(logs),
        "booking_share": booking_share,
        "test_requests": len(test_cases),
        "naive_weights": naive_weights,
        "corrected_weights": corrected_weights,
        "evaluation": evaluation,
        "sweep": sweep,
    }


def as_percent_table(table: pd.DataFrame) -> pd.DataFrame:
    """Show rate columns as percentages and the rest to 3 decimals."""
    shown = table.copy()
    for column in shown.columns:
        if column in RATE_COLUMNS:
            shown[column] = (100 * shown[column]).round(1)
        elif column != "Fairness strength (λ)":
            shown[column] = shown[column].round(3)
    return shown.rename(columns={column: f"{column} (%)" for column in RATE_COLUMNS})


def mean_gap_points(weights: dict[str, float]) -> float:
    """Average absolute difference from the hidden truth, in percentage points."""
    return 100 * float(np.mean([abs(weights[f] - TRUE_WEIGHTS[f]) for f in WEIGHTS]))


def show_simulation_setup() -> None:
    with st.expander("How the simulated customers work", expanded=False):
        st.markdown(
            f"""
Each simulated customer secretly judges garages with **hidden weights** over the same six factor
scores the app uses. The hidden weights deliberately differ from the hand-tuned ones, so we can see
whether the learning step finds the truth.

- **Position bias:** customers look at position 1–5 with probability
  {", ".join(f"{p:.0%}" for p in POSITION_EXAMINE)}. Top slots get clicked partly *because* they are on top.
- **Choice:** each shown garage's pull is `look-chance × e^({CHOICE_SHARPNESS:g} × true score)`;
  booking nothing has pull `e^({CHOICE_SHARPNESS:g} × {NO_BOOKING_SCORE})`. The customer picks in proportion to pull.
- **Logs** record what a real system should store: the factor scores of every garage shown, its position,
  and which one (if any) was booked.
"""
        )
        setup = pd.DataFrame({
            "Factor": [FACTOR_LABELS[f] for f in WEIGHTS],
            "Hand-tuned (live app)": [f"{WEIGHTS[f]:.0%}" for f in WEIGHTS],
            "Hidden truth (simulated)": [f"{TRUE_WEIGHTS[f]:.0%}" for f in WEIGHTS],
        })
        st.dataframe(setup, hide_index=True, width="stretch")


def show_learned_weights(results: dict) -> None:
    st.header("1. Learn the weights from bookings")
    st.markdown(
        f"The live app (hand-tuned weights) served **{results['logged_requests']:,}** simulated requests; "
        f"**{results['booking_share']:.0%}** ended in a booking. A choice model was then fitted to those bookings."
    )
    comparison = pd.DataFrame(
        {
            "Hand-tuned": [100 * WEIGHTS[f] for f in WEIGHTS],
            "Hidden truth": [100 * TRUE_WEIGHTS[f] for f in WEIGHTS],
            "Learned, naive": [100 * results["naive_weights"][f] for f in WEIGHTS],
            "Learned, position-corrected": [100 * results["corrected_weights"][f] for f in WEIGHTS],
        },
        index=[FACTOR_LABELS[f] for f in WEIGHTS],
    ).round(1)

    st.bar_chart(
        comparison, stack=False, horizontal=True, sort=False, y_label="Weight (%) — simulated", height=420
    )
    st.dataframe(comparison, width="stretch")

    gap_hand = mean_gap_points(WEIGHTS)
    gap_naive = mean_gap_points(results["naive_weights"])
    gap_corrected = mean_gap_points(results["corrected_weights"])
    metric_cols = st.columns(3)
    metric_cols[0].metric("Hand-tuned: avg gap to truth", f"{gap_hand:.1f} pts")
    metric_cols[1].metric("Learned, naive: avg gap", f"{gap_naive:.1f} pts", delta=f"{gap_naive - gap_hand:.1f}", delta_color="inverse")
    metric_cols[2].metric(
        "Position-corrected: avg gap", f"{gap_corrected:.1f} pts", delta=f"{gap_corrected - gap_hand:.1f}", delta_color="inverse"
    )
    st.caption(
        "Naive learning credits garages' features for clicks that really came from being shown at the top, "
        "so it drifts back towards the weights that produced the ranking. Correcting for position bias removes that echo."
    )


def show_evaluation(results: dict) -> None:
    st.header("2. Offline evaluation on unseen requests")
    st.markdown(
        f"Every policy ranks the same **{results['test_requests']:,}** new simulated requests. "
        "Results are expected values under the simulated customer model, so they are stable between runs."
    )
    st.dataframe(as_percent_table(results["evaluation"]), width="stretch")

    evaluation = results["evaluation"]
    baseline = evaluation.loc["Baseline (distance only)"]
    hand = evaluation.loc["Hand-tuned weights (live app)"]
    learned = evaluation.loc["Learned, position-corrected"]
    st.markdown(
        f"""
- **Higher is better:** NDCG@5, booking rate, top-1 booking, completed jobs. **Lower is better:** over-budget shown,
  busiest-3 share, exposure Gini.
- Hand-tuned vs distance-only: booking rate **{baseline['Booking rate']:.1%} → {hand['Booking rate']:.1%}**,
  NDCG@5 **{baseline['NDCG@5']:.3f} → {hand['NDCG@5']:.3f}**.
- Learned (position-corrected) vs hand-tuned: booking rate **{hand['Booking rate']:.1%} → {learned['Booking rate']:.1%}**,
  completed jobs **{hand['Completed jobs']:.1%} → {learned['Completed jobs']:.1%}**.
- But the learned weights concentrate attention more (exposure Gini **{hand['Exposure Gini']:.3f} → {learned['Exposure Gini']:.3f}**).
  Better matching alone can starve other garages, which is what step 3 addresses.
"""
    )


def show_tradeoff(results: dict) -> None:
    st.header("3. Balance match quality against fair distribution of work")
    st.markdown(
        "Multi-objective re-ranking on top of the learned weights: "
        "`adjusted score = match score − λ × 100 × max(0, garage's share of recent attention − fair share)`. "
        "λ = 0 always shows the best match; larger λ spreads work across more garages."
    )
    sweep = results["sweep"]
    chosen = st.select_slider("Fairness strength λ", options=FAIRNESS_STRENGTHS, value=1.0)
    row = sweep[sweep["Fairness strength (λ)"] == chosen].iloc[0]
    start = sweep.iloc[0]

    metric_cols = st.columns(4)
    metric_cols[0].metric("Booking rate", f"{row['Booking rate']:.1%}", delta=f"{100 * (row['Booking rate'] - start['Booking rate']):.1f} pts")
    metric_cols[1].metric("NDCG@5", f"{row['NDCG@5']:.3f}", delta=f"{row['NDCG@5'] - start['NDCG@5']:.3f}")
    metric_cols[2].metric(
        "Busiest-3 share", f"{row['Busiest-3 share']:.1%}",
        delta=f"{100 * (row['Busiest-3 share'] - start['Busiest-3 share']):.1f} pts", delta_color="inverse",
    )
    metric_cols[3].metric(
        "Exposure Gini", f"{row['Exposure Gini']:.3f}",
        delta=f"{row['Exposure Gini'] - start['Exposure Gini']:.3f}", delta_color="inverse",
    )
    st.caption("Changes are relative to λ = 0.")

    chart_data = sweep.set_index("Fairness strength (λ)")[["NDCG@5", "Booking rate", "Busiest-3 share", "Exposure Gini"]]
    st.line_chart(chart_data, x_label="Fairness strength λ (simulated)", y_label="Value (0–1)", height=320)
    st.dataframe(as_percent_table(sweep), hide_index=True, width="stretch")
    st.caption(
        "This is a business decision, not a technical one: the table is the menu of trade-offs to choose from."
    )


def show_bayesian(garages: pd.DataFrame) -> None:
    st.header("4. Rating confidence (Bayesian average)")
    st.markdown(
        "A 4.9★ garage with 5 reviews should not automatically beat a 4.8★ garage with 340. "
        "Each rating is blended with the marketplace average as if the garage had *m* extra average reviews: "
        "`adjusted = (n × rating + m × average) / (n + m)`."
    )
    prior_count = st.slider("Pretend reviews m", min_value=0, max_value=100, value=PRIOR_REVIEW_COUNT, step=5)
    adjusted = apply_bayesian_ratings(garages, prior_count)

    ratings = pd.DataFrame({
        "Garage": adjusted["garage_name"],
        "Reviews": adjusted["review_count"].astype("Int64"),
        "Raw rating": adjusted["raw_rating"].round(2),
        "Adjusted rating": adjusted["customer_rating"].round(2),
        "Change": (adjusted["customer_rating"] - adjusted["raw_rating"]).round(2),
    }).sort_values("Change")
    st.dataframe(ratings, hide_index=True, width="stretch")

    st.subheader("Effect on a live ranking (hand-tuned weights)")
    cols = st.columns(4)
    repair_type = cols[0].selectbox("Repair", REPAIR_TYPES, index=REPAIR_TYPES.index("engine"))
    vehicle_label = cols[1].selectbox("Vehicle", list(VEHICLE_TYPES), index=0)
    location = cols[2].selectbox("Location", list(CUSTOMER_LOCATIONS), index=list(CUSTOMER_LOCATIONS).index("Al Wakrah"))
    budget = cols[3].number_input("Budget (QAR)", min_value=50, max_value=20000, value=1000, step=50)

    lat, lon = CUSTOMER_LOCATIONS[location]
    request = {
        "repair_type": repair_type,
        "customer_lat": lat,
        "customer_lon": lon,
        "budget_qar": float(budget),
        "vehicle_type": VEHICLE_TYPES[vehicle_label],
        "top_n": None,
    }
    before = rank_multi_factor(garages, **request)
    after = rank_multi_factor(adjusted, **request)
    if before.empty:
        st.info("No garage offers this repair for this vehicle type.")
        return

    rank_before = dict(zip(before["garage_id"], before["rank"]))
    effect = pd.DataFrame({
        "New rank": after["rank"],
        "Old rank": after["garage_id"].map(rank_before),
        "Garage": after["garage_name"],
        "Reviews": after["review_count"].astype("Int64"),
        "Raw rating": after["raw_rating"].round(2),
        "Adjusted rating": after["customer_rating"].round(2),
        "New score": after["final_score"].round(1),
    }).head(5)
    st.dataframe(effect, hide_index=True, width="stretch")


def show_next_steps() -> None:
    st.header("5. With real data")
    st.markdown(
        """
- **Log from day one:** request, every garage shown with its position and factor scores, then viewed / quoted /
  booked / completed / rated / cancelled. Without positions and scores you cannot learn or evaluate later.
- **Measure position bias** with a small randomised experiment (e.g. occasionally swap positions 2 and 3).
- **Explore:** give promising new garages an occasional slot so the system can learn about them.
- **A/B test** each new weight set against the live one on real traffic before rolling it out.
"""
    )


def main() -> None:
    st.set_page_config(page_title="GarageMatch · Evaluation Lab", page_icon="🧪", layout="wide")
    st.title("🧪 Evaluation Lab")
    st.markdown(
        "How GarageMatch would **learn from feedback, measure ranking quality and balance competing goals** "
        "once real bookings exist."
    )
    st.warning(
        "**Everything on this page is simulated.** Customers, their hidden preferences and their bookings are generated "
        "by a model we control. This demonstrates that the methods work, not how real customers behave."
    )

    garages = get_garages()
    control_cols = st.columns([2, 1, 3])
    training_requests = control_cols[0].select_slider(
        "Simulated training requests", options=[1000, 2000, 5000, 10000], value=5000
    )
    seed = int(control_cols[1].number_input("Random seed", min_value=0, max_value=9999, value=7, step=1))

    show_simulation_setup()
    results = run_lab(training_requests, seed)
    show_learned_weights(results)
    show_evaluation(results)
    show_tradeoff(results)
    show_bayesian(garages)
    show_next_steps()


main()
