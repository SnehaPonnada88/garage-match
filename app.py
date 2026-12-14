"""GarageMatch - Streamlit interface.

Run with:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

from data import CUSTOMER_LOCATIONS, REPAIR_TYPES, VEHICLE_TYPES, load_garages
from ranking import (
    FACTOR_LABELS,
    WEIGHTS,
    compare_rankings,
    rank_baseline,
    rank_multi_factor,
)

REPAIR_LABELS = {
    "engine": "Engine",
    "brakes": "Brakes",
    "ac": "Air conditioning (AC)",
    "tyres": "Tyres",
    "electrical": "Electrical",
    "transmission": "Transmission",
    "suspension": "Suspension",
}


@st.cache_data
def get_garages() -> pd.DataFrame:
    return load_garages()


def format_rating(rating: float) -> str:
    return "n/a" if pd.isna(rating) else f"{rating:.1f} ★"


def format_price(price: float) -> str:
    return "n/a" if pd.isna(price) else f"QAR {price:,.0f}"


def format_minutes(minutes: float) -> str:
    return "n/a" if pd.isna(minutes) else f"{minutes:.0f} min"


def summary_table(ranked: pd.DataFrame, include_score: bool) -> pd.DataFrame:
    """Compact table of the key facts for each ranked garage."""
    table = pd.DataFrame({
        "Rank": ranked["rank"],
        "Garage": ranked["garage_name"],
        "Area": ranked["area"],
        "Distance": ranked["distance_km"].map(lambda km: f"{km:.1f} km"),
        "Est. price": ranked["estimated_price_qar"].map(format_price),
        "Availability": ranked["availability"].str.capitalize(),
        "Rating": ranked["customer_rating"].map(format_rating),
        "Completion": ranked["job_completion_rate"].map(lambda r: "n/a" if pd.isna(r) else f"{r:.0%}"),
        "Response": ranked["avg_response_minutes"].map(format_minutes),
    })
    if include_score:
        table.insert(2, "Score /100", ranked["final_score"].round(1))
    return table


def contribution_table(garage: pd.Series) -> pd.DataFrame:
    """One row per factor: normalised score, weight and points contributed."""
    rows = []
    for factor, weight in WEIGHTS.items():
        rows.append({
            "Factor": FACTOR_LABELS[factor],
            "Score (0–1)": round(garage[f"score_{factor}"], 2),
            "Weight": f"{weight:.0%}",
            "Points": round(garage[f"contribution_{factor}"], 1),
            "Max points": round(100 * weight, 1),
        })
    return pd.DataFrame(rows)


def show_baseline(baseline: pd.DataFrame, improved_full: pd.DataFrame) -> None:
    st.caption("Eligible garages sorted by straight-line distance only. Price, availability and quality are ignored.")
    table = summary_table(baseline, include_score=False)
    # The multi-factor score is shown for reference only; it does not affect the baseline order.
    reference_scores = dict(zip(improved_full["garage_id"], improved_full["final_score"]))
    table.insert(2, "Multi-factor score (ref.)", baseline["garage_id"].map(reference_scores).round(1).values)
    st.dataframe(table, hide_index=True, width="stretch")
    for _, garage in baseline.iterrows():
        st.markdown(f"- **{garage['garage_name']}** — {garage['explanation']}")


def show_improved(improved: pd.DataFrame) -> None:
    weight_text = ", ".join(f"{FACTOR_LABELS[f]} {w:.0%}" for f, w in WEIGHTS.items())
    st.caption(f"Weighted score out of 100. Weights: {weight_text}.")
    st.dataframe(summary_table(improved, include_score=True), hide_index=True, width="stretch")

    for _, garage in improved.iterrows():
        with st.container(border=True):
            title_col, score_col = st.columns([4, 1])
            title_col.markdown(f"#### #{garage['rank']} {garage['garage_name']}")
            title_col.caption(garage["area"])
            score_col.metric("Score", f"{garage['final_score']:.1f}")

            facts = st.columns(5)
            facts[0].metric("Price", format_price(garage["estimated_price_qar"]))
            facts[1].metric("Distance", f"{garage['distance_km']:.1f} km")
            facts[2].metric("Availability", garage["availability"].capitalize())
            facts[3].metric("Rating", format_rating(garage["customer_rating"]))
            facts[4].metric("Response", format_minutes(garage["avg_response_minutes"]))

            st.info(garage["explanation"])

            contributions = contribution_table(garage)
            chart_col, table_col = st.columns([1, 1])
            chart_col.bar_chart(contributions, x="Factor", y="Points", horizontal=True, height=230)
            table_col.dataframe(contributions, hide_index=True, width="stretch")


def show_comparison(baseline_full: pd.DataFrame, improved_full: pd.DataFrame) -> None:
    st.caption(
        "Left: what a distance-only marketplace would recommend. Right: the multi-factor recommendation. "
        "The 'its … rank' columns show where each garage lands under the other algorithm."
    )
    comparison = compare_rankings(baseline_full, improved_full)
    st.dataframe(comparison, hide_index=True, width="stretch")

    baseline_ids = set(baseline_full.head(5)["garage_id"])
    improved_ids = set(improved_full.head(5)["garage_id"])
    promoted = improved_full[improved_full["garage_id"].isin(improved_ids - baseline_ids)]
    dropped = baseline_full[baseline_full["garage_id"].isin(baseline_ids - improved_ids)]

    if promoted.empty and dropped.empty:
        st.write("Both algorithms recommend the same five garages; only the order differs.")
    for _, garage in promoted.iterrows():
        st.write(f"➕ **{garage['garage_name']}** enters the top 5 (multi-factor #{garage['rank']}). {garage['explanation']}")
    improved_lookup = improved_full.set_index("garage_id")
    for _, garage in dropped.iterrows():
        reason = improved_lookup.loc[garage["garage_id"], "explanation"]
        st.write(f"➖ **{garage['garage_name']}** leaves the top 5 (baseline #{garage['rank']}). {reason}")


def main() -> None:
    st.set_page_config(page_title="GarageMatch", page_icon="🔧", layout="wide")
    st.title("🔧 GarageMatch")
    st.markdown("**An explainable garage matching & ranking engine** — portfolio prototype.")
    st.warning(
        "All garages, prices, ratings and locations are **synthetic** and fictional. "
        "This is not real Gartally data. Scores come from documented heuristics, not a trained model."
    )

    garages = get_garages()

    with st.form("request_form"):
        st.subheader("Repair request")
        col1, col2, col3, col4 = st.columns(4)
        vehicle_label = col1.selectbox("Vehicle type", list(VEHICLE_TYPES))
        repair_type = col2.selectbox("Repair needed", REPAIR_TYPES, format_func=lambda r: REPAIR_LABELS[r])
        location_name = col3.selectbox("Your location (Doha)", list(CUSTOMER_LOCATIONS))
        budget_qar = col4.number_input("Maximum budget (QAR)", min_value=50, max_value=20000, value=600, step=50)
        submitted = st.form_submit_button("Find Best Garages", type="primary")

    if submitted:
        st.session_state["last_request"] = {
            "vehicle_type": VEHICLE_TYPES[vehicle_label],
            "repair_type": repair_type,
            "location_name": location_name,
            "budget_qar": float(budget_qar),
        }

    request = st.session_state.get("last_request")
    if request is None:
        st.info("Fill in the request and press **Find Best Garages**.")
        return

    customer_lat, customer_lon = CUSTOMER_LOCATIONS[request["location_name"]]
    common = {
        "garages": garages,
        "repair_type": request["repair_type"],
        "customer_lat": customer_lat,
        "customer_lon": customer_lon,
        "vehicle_type": request["vehicle_type"],
    }
    baseline_full = rank_baseline(**common, top_n=None)
    improved_full = rank_multi_factor(**common, budget_qar=request["budget_qar"], top_n=None)

    if improved_full.empty:
        st.error("No garage in the dataset offers this repair for this vehicle type.")
        return

    st.success(
        f"{len(improved_full)} eligible garages for **{REPAIR_LABELS[request['repair_type']]}** near "
        f"**{request['location_name']}** with a budget of **QAR {request['budget_qar']:,.0f}**."
    )

    tab_baseline, tab_improved, tab_compare = st.tabs(
        ["A. Baseline ranking", "B. Multi-factor ranking", "C. Side-by-side comparison"]
    )
    with tab_baseline:
        show_baseline(baseline_full.head(5), improved_full)
    with tab_improved:
        show_improved(improved_full.head(5))
    with tab_compare:
        show_comparison(baseline_full, improved_full)


if __name__ == "__main__":
    main()
