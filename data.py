"""Loading and cleaning of the SYNTHETIC garage dataset.

All garages, prices, ratings and locations in data/garages.csv are fictional.
They are NOT real Gartally data and do not describe real businesses.
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "garages.csv"

REPAIR_TYPES: list[str] = [
    "engine",
    "brakes",
    "ac",
    "tyres",
    "electrical",
    "transmission",
    "suspension",
]

# Display label -> value stored in the dataset's vehicle_types column.
VEHICLE_TYPES: dict[str, str] = {
    "Sedan / hatchback": "sedan",
    "SUV": "suv",
    "Pickup truck": "pickup",
    "Luxury / performance": "luxury",
}

# Predefined, synthetic customer pick-up points in Doha (latitude, longitude).
CUSTOMER_LOCATIONS: dict[str, tuple[float, float]] = {
    "West Bay": (25.3220, 51.5280),
    "Al Sadd": (25.2850, 51.4980),
    "The Pearl": (25.3700, 51.5510),
    "Lusail": (25.4250, 51.4950),
    "Al Wakrah": (25.1716, 51.6034),
    "Al Rayyan": (25.2950, 51.4300),
    "Old Airport": (25.2620, 51.5600),
    "Al Gharrafa": (25.3350, 51.4650),
}

VALID_AVAILABILITY = {"available", "limited", "unavailable"}

# A garage cannot be matched at all without these fields, so rows missing them are dropped.
REQUIRED_COLUMNS = ["garage_id", "garage_name", "specialties", "latitude", "longitude"]

NUMERIC_COLUMNS = [
    "latitude",
    "longitude",
    "estimated_price_qar",
    "customer_rating",
    "job_completion_rate",
    "avg_response_minutes",
    "review_count",
]


def parse_list(value: object) -> list[str]:
    """Turn a semicolon-separated cell such as 'engine;Brakes ' into ['engine', 'brakes']."""
    if not isinstance(value, str):
        return []
    return [item.strip().lower() for item in value.split(";") if item.strip()]


def clean_garage_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise raw garage rows.

    Rules (kept deliberately simple and visible):
    - Rows missing an ID, name, specialties or coordinates are dropped (they cannot be matched).
    - Rows with impossible coordinates are dropped.
    - Numeric fields that cannot be parsed, or are out of range, become NaN.
      The scoring functions in ranking.py give NaN the worst score (0) for that factor,
      so missing data never helps a garage.
    - Unknown availability values become 'unknown' (scored as 0).
    """
    garages = raw.copy()

    for column in NUMERIC_COLUMNS:
        if column in garages.columns:
            garages[column] = pd.to_numeric(garages[column], errors="coerce")
        else:
            garages[column] = float("nan")

    for column in ["specialties", "core_specialties", "vehicle_types"]:
        if column not in garages.columns:
            garages[column] = ""
        garages[column] = garages[column].apply(parse_list)

    # Drop rows that cannot be matched.
    garages = garages.dropna(subset=["garage_id", "garage_name", "latitude", "longitude"])
    garages = garages[garages["specialties"].apply(len) > 0]
    garages = garages[garages["latitude"].between(-90, 90) & garages["longitude"].between(-180, 180)]

    # Out-of-range values are treated as missing rather than silently clipped.
    garages.loc[~garages["customer_rating"].between(1, 5), "customer_rating"] = float("nan")
    garages.loc[~garages["job_completion_rate"].between(0, 1), "job_completion_rate"] = float("nan")
    garages.loc[~(garages["estimated_price_qar"] > 0), "estimated_price_qar"] = float("nan")
    garages.loc[~(garages["avg_response_minutes"] >= 0), "avg_response_minutes"] = float("nan")
    garages.loc[~(garages["review_count"] >= 0), "review_count"] = float("nan")

    if "availability" not in garages.columns:
        garages["availability"] = "unknown"
    garages["availability"] = garages["availability"].fillna("").astype(str).str.strip().str.lower()
    garages.loc[~garages["availability"].isin(VALID_AVAILABILITY), "availability"] = "unknown"

    garages["garage_id"] = garages["garage_id"].astype(str).str.strip()
    garages["garage_name"] = garages["garage_name"].astype(str).str.strip()
    if "area" not in garages.columns:
        garages["area"] = ""

    return garages.reset_index(drop=True)


def load_garages(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the synthetic CSV and return a cleaned DataFrame."""
    raw = pd.read_csv(path)
    return clean_garage_data(raw)
