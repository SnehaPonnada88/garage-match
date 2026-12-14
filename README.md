# GarageMatch — An Explainable Garage Matching & Ranking Engine

A small portfolio prototype showing how a car-services marketplace could match a customer's
repair request to the most suitable garages, rank them, and explain every ranking decision.

**Live demo:** https://garage-match-sneha.streamlit.app/ (main ranking app, plus the Evaluation Lab in the sidebar)

> **Synthetic data, heuristic scoring.** Every garage, price, rating and location in this project is
> fictional and was invented for demonstration. It is **not** real Gartally data. The ranking uses
> transparent, hand-designed scoring rules — **not** a trained machine-learning model.

---

## 1. Objective

1. Accept a customer's repair request (vehicle type, repair, location, budget).
2. Find the garages that can do the job.
3. Score each garage, rank them, and show the top five.
4. Explain each score using the actual numbers behind it.
5. Compare a naive distance-only ranking with an improved multi-factor ranking.

## 2. Problem statement

When a car owner submits a repair request, the marketplace must decide which garages to recommend.
The obvious approach — "show the nearest garages" — ignores things customers care about: whether the
garage is actually good at this repair, whether it fits their budget, whether it can take the job now,
and whether it will respond quickly. A poor recommendation costs the marketplace twice: the customer
has a bad experience and good garages lose work to merely nearby ones.

GarageMatch shows how a simple, explainable multi-factor score fixes this, and makes the difference
visible by putting the two rankings side by side.

## 3. Architecture

```
garage_match/
├── app.py                     Streamlit UI: request form, results tabs, tables and charts
├── pages/1_Evaluation_Lab.py  Second page: simulated feedback, learning, evaluation, fairness
├── ranking.py                 Both ranking algorithms, all scoring functions, weights, explanations
├── data.py                    CSV loading, validation/cleaning, predefined Doha locations
├── simulation.py              Simulated customers (hidden preferences, position bias) and feedback logs
├── learning.py                Learning weights from bookings; Bayesian (confidence-adjusted) ratings
├── evaluation.py              Offline metrics (NDCG, booking rate, exposure) and the fairness trade-off
├── data/garages.csv           15 synthetic garages
├── tests/test_ranking.py
├── tests/test_evaluation_lab.py
├── requirements.txt
└── README.md
```

Data flows in one direction:

```
garages.csv ──► data.load_garages()  (clean + validate)
                      │
customer request ─────┤
                      ▼
          ranking.find_eligible_garages()   (shared eligibility filter)
              │                         │
              ▼                         ▼
   rank_baseline()             rank_multi_factor()
   (sort by distance)          (6 factor scores → weighted sum → sort → explain)
              │                         │
              └──────► compare_rankings() ◄──────┘
                              │
                              ▼
                         app.py (UI)
```

`ranking.py` has no Streamlit dependency, so the algorithms can be tested and reused on their own.
The Evaluation Lab modules (`simulation.py`, `learning.py`, `evaluation.py`) build on `ranking.py`
and reuse its scoring functions, so the lab can never drift from what the app actually ranks.

## 4. Dataset

`data/garages.csv` contains 15 fictional garages spread across real Doha districts (The Pearl, West Bay,
Al Sadd, Al Wakrah, Lusail, Industrial Area, …).

| Column | Meaning |
|---|---|
| `garage_id`, `garage_name`, `area` | Identity and district |
| `specialties` | Repairs the garage performs (`;`-separated) |
| `core_specialties` | Subset that is the garage's main trade |
| `vehicle_types` | Vehicles serviced: `sedan`, `suv`, `pickup`, `luxury` |
| `latitude`, `longitude` | Location |
| `estimated_price_qar` | Estimated price for a standard job, QAR |
| `customer_rating` | 1–5 stars |
| `job_completion_rate` | Share of accepted jobs completed, 0–1 |
| `availability` | `available`, `limited` or `unavailable` |
| `avg_response_minutes` | Average time to respond to a request |
| `review_count` | Number of customer reviews behind the rating (used by the Evaluation Lab's Bayesian rating) |

The profiles are deliberately varied so the algorithms have real trade-offs to make, for example:

- **Corniche Quick Fix** / **West Bay Express** — very close to West Bay, but low ratings (2.9★, 3.1★).
- **Desert Falcon Motors** — 4.9★ but in Al Wakrah, far from most customers.
- **Lusail Precision Euro Specialists** — engine/transmission specialist, QAR 1,650.
- **Industrial Area Budget Motors** — QAR 290, but ~110 min response time.
- **Al Hilal Tyre & Brake Centre**, **Salwa Road Auto Electric** — reliable, available, fairly priced.
- **Msheireb Motor Works** — central, but currently unavailable.

**Cleaning rules** (`data.clean_garage_data`): rows without an ID, name, coordinates or any specialty are
dropped (they cannot be matched). Unparseable or out-of-range numbers (e.g. a 9-star rating, a 150%
completion rate, a negative price) become missing. Unknown availability values become `unknown`.
Missing values always score **0** for that factor, so missing data can never help a garage.

## 5. The two ranking approaches

Both algorithms first apply the same **eligibility filter**: the garage must list the requested repair
in `specialties` and service the customer's vehicle type. This keeps the comparison fair — the only
difference is how eligible garages are ordered.

### Version 1 — Baseline (`rank_baseline`)

Sort eligible garages by straight-line (Haversine) distance, nearest first. Ties → `garage_id`.
This is what a simple "nearest provider" marketplace does.

### Version 2 — Multi-factor (`rank_multi_factor`)

Each eligible garage gets six factor scores, each normalised to **0–1**:

| Factor | Weight | Formula |
|---|---|---|
| Repair expertise | 25% | 1.0 if the repair is a *core* specialty, 0.6 if only *supported* |
| Price competitiveness | 20% | within budget: `1 − 0.5 · price/budget` (1.0 → 0.5); over budget: `0.5 · (1 − overrun / (0.5 · budget))` (0.5 → 0 at +50%) |
| Distance | 20% | `1 − distance_km / 30`, floored at 0 |
| Availability | 15% | available 1.0 · limited 0.5 · unavailable/unknown 0.0 |
| Reliability | 10% | `0.6 · (rating − 1)/4 + 0.4 · (completion − 0.5)/0.5`, each part clamped to 0–1 |
| Response speed | 10% | 1 at ≤10 min, 0 at ≥120 min, linear between |

**Final score (0–100)**

```
final_score = 100 · Σ weight_f · score_f
contribution_f = 100 · weight_f · score_f      (shown per factor in the UI; they add up to the final score)
```

Because every factor score is in [0, 1] and the weights sum to 1, the final score is always in [0, 100].

**Why these shapes**

- *Price* is continuous at the budget (both sides give 0.5), so a QAR 1 change never causes a jump,
  but every riyal above budget costs far more than a riyal below it.
- *Completion rate* is normalised from a 50% floor because real completion rates cluster between 75% and
  98%; on a raw 0–1 scale every garage would look the same.
- *Distance* uses a 30 km horizon — roughly the width of greater Doha.

**Deterministic ordering.** Scores are rounded to 6 decimals (removing floating-point noise), then
sorted by score ↓, distance ↑, `garage_id` ↑. The same request always gives the same order, regardless of
the order of rows in the CSV.

**Explanations** are generated from the computed scores (`explain_multi_factor`): factors scoring
≥ 0.75 are listed as strengths (largest contribution first) and factors scoring < 0.6 as weaknesses
(most points lost first), each with the garage's real values. Nothing is hardcoded per garage.

### Experimenting with weights

All tunable values are at the top of `ranking.py` under **CONFIGURATION**:

```python
WEIGHTS = {
    "expertise": 0.25,
    "price": 0.20,
    "distance": 0.20,
    "availability": 0.15,
    "reliability": 0.10,
    "response_speed": 0.10,
}
```

`validate_weights` rejects missing factors, negative weights, or weights that don't sum to 1.

## 6. Install and run (Windows, PowerShell)

Requires Python 3.10+.

```powershell
cd garage_match
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The **Evaluation Lab** is the second page in the left sidebar.
Run the tests with:

```powershell
python -m pytest -q
```

If PowerShell blocks `Activate.ps1`, either run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or skip activation and call the venv's
Python directly: `.\.venv\Scripts\python -m streamlit run app.py`.

## 7. Example output

Request: **Brakes**, sedan, customer in **West Bay**, budget **QAR 600**.

| Rank | Baseline (distance only) | km | Its multi-factor rank | Multi-factor | Score | Its baseline rank |
|---|---|---|---|---|---|---|
| 1 | West Bay Express Lube & Brakes | 0.4 | 2 | Al Hilal Tyre & Brake Centre | 87.4 | 7 |
| 2 | Corniche Quick Fix | 0.4 | 4 | West Bay Express Lube & Brakes | 84.9 | 1 |
| 3 | Msheireb Motor Works | 3.9 | 10 | Sadd Street Garage | 84.3 | 4 |
| 4 | Sadd Street Garage | 5.3 | 3 | Corniche Quick Fix | 78.0 | 2 |
| 5 | Pearl Coast Auto Care | 5.9 | 6 | Gharrafa Family Garage | 75.8 | 6 |

Generated explanations:

- **#1 Al Hilal Tyre & Brake Centre** — *Ranked #1 (87.4/100) because it lists brakes as a core
  specialty, is close by (7.5 km), has availability now, responds quickly (~12 min) and has a strong
  track record (4.3★, 91% job completion).*
- **#4 Corniche Quick Fix** — *… Held back because it has a weaker track record (2.9★, 78% job completion).*
- **Msheireb Motor Works** drops from baseline #3 to #10 — *Held back because it exceeds the budget by
  QAR 180 (QAR 780) and is currently unavailable.*

The baseline would have recommended an unavailable, over-budget garage in third place; the
multi-factor ranking replaces it with garages the customer can actually book.

## 8. Evaluation Lab: learning, evaluation and multi-objective ranking

The hand-tuned weights are a sensible day-one guess. The Evaluation Lab shows what happens next,
once bookings exist: **log feedback → learn weights → evaluate offline → balance competing goals.**

> **Everything in the lab is simulated.** There is no real booking data, so the lab invents customers
> whose preferences we control and checks whether the methods recover them. This proves the *methods*
> work; it says nothing about how real customers in Doha behave.

### 8.1 Simulated customers (`simulation.py`)

- Customers secretly judge garages with **hidden weights** over the same six factor scores, deliberately
  different from the hand-tuned ones: expertise 15%, price 15%, distance 10%, availability 20%,
  **reliability 30%**, response speed 10%.
- **Position bias:** customers look at positions 1–5 with probability 100%, 70%, 50%, 35%, 25%.
- **Choice (position-biased multinomial logit):** each shown garage's pull is
  `look-chance × e^(8 × true score)`; booking nothing has pull `e^(8 × 0.6)`. One option is picked at random
  in proportion to its pull.
- The "live app" (hand-tuned weights) serves the simulated requests and logs, for every request, the factor
  scores of each garage shown, its position, and which garage (if any) was booked.

### 8.2 Learning weights from bookings (`learning.py`)

A multinomial-logit choice model is fitted to the logs by gradient ascent (NumPy only):

```
P(book garage i) = e^(θ·x_i + offset_i) / (e^c + Σ_j e^(θ·x_j + offset_j))
x_i = six factor scores, θ = learned importance, c = appeal of booking nothing
offset_i = log(chance position i is looked at)   ← the position-bias correction
```

θ is turned back into app weights by setting negatives to 0 and rescaling to sum to 1, so the learned model
is still the same readable weighted score.

Result with the lab's defaults (5,000 simulated requests, seed 7), weights in %:

| Factor | Hand-tuned | Hidden truth | Learned, naive | Learned, position-corrected |
|---|---|---|---|---|
| Expertise | 25 | 15 | 21.0 | 13.5 |
| Price | 20 | 15 | 15.3 | 14.8 |
| Distance | 20 | 10 | 12.4 | 9.3 |
| Availability | 15 | 20 | 15.3 | 20.3 |
| Reliability | 10 | 30 | 23.6 | 31.4 |
| Response speed | 10 | 10 | 12.4 | 10.7 |

The naive model (no offset) credits a garage's features for bookings that really came from being shown at
the top, so it drifts back towards the hand-tuned weights that ordered the list. Correcting for position
bias recovers the hidden truth closely. In a real system the position look-chances would be measured with a
small randomised experiment.

### 8.3 Offline evaluation (`evaluation.py`)

Every policy ranks the same 2,000 **new** simulated requests. Metrics are expected values under the
simulated customer model, so they do not fluctuate between runs.

| Policy | NDCG@5 | Booking rate | Top-1 booking | Completed jobs | Over-budget shown | Busiest-3 share | Exposure Gini |
|---|---|---|---|---|---|---|---|
| Baseline (distance only) | 0.702 | 89.0% | 32.2% | 79.8% | 29.2% | 37.3% | 0.317 |
| Hand-tuned (live app) | 0.966 | 92.0% | 49.5% | 83.7% | 25.3% | 36.4% | 0.292 |
| Learned, naive | 0.995 | 92.2% | 50.3% | 84.7% | 28.2% | 39.7% | 0.350 |
| Learned, position-corrected | 1.000 | 92.2% | 50.2% | 85.0% | 29.4% | 41.8% | 0.394 |
| Hidden truth (upper bound) | 1.000 | 92.2% | 50.2% | 84.9% | 29.1% | 41.7% | 0.387 |

- **NDCG@5:** are the truly best garages near the top? Relevance = how much better than booking nothing a
  garage truly is, `max(0, true score − 0.6)`.
- **Booking / top-1 / completed:** expected share of requests ending in a booking, a booking of the #1
  garage, and a completed job.
- **Over-budget shown:** share of shown garages priced above the budget.
- **Busiest-3 share / exposure Gini:** how concentrated customer attention is across garages
  (Gini 0 = perfectly even).

Two things to notice:

1. Learning improves match quality, but it also shows **more over-budget garages**, because the simulated
   customers care less about price than the hand-tuned weights assumed. A learned model optimises what
   customers do, which is not always what the business wants to promise.
2. Better matching **concentrates work** on fewer garages (Gini 0.292 → 0.394), which can starve the supply
   side of the marketplace. That's why the next step exists.

### 8.4 Multi-objective re-ranking: quality vs fairness

```
adjusted score = match score − λ × 100 × max(0, garage's share of recent attention − 1/number of garages)
```

"Recent attention" decays by 1% per request, so it remembers roughly the last 100 requests. λ is a dial between
"always show the best match" (λ = 0) and "spread the work" (large λ). On top of the position-corrected weights:

| λ | NDCG@5 | Booking rate | Busiest-3 share | Exposure Gini |
|---|---|---|---|---|
| 0 | 1.000 | 92.2% | 41.8% | 0.394 |
| 0.5 | 0.999 | 92.2% | 39.5% | 0.372 |
| 1 | 0.995 | 92.2% | 37.4% | 0.347 |
| 2 | 0.977 | 92.0% | 33.1% | 0.282 |
| 5 | 0.937 | 91.7% | 27.3% | 0.180 |

At λ = 1 attention is noticeably more even, while booking rate is unchanged and NDCG drops by only 0.005.
Choosing λ is a business decision; the table is the menu.

### 8.5 Rating confidence (Bayesian average)

```
adjusted rating = (n × rating + m × marketplace average) / (n + m),   m = 20 "pretend" reviews
```

A 4.9★ garage with 12 reviews no longer beats well-proven garages automatically. Example (engine repair, sedan,
Al Wakrah, QAR 1,000 budget): Desert Falcon Motors (4.9★ from 12 reviews → 4.40★) drops from #1 to #2, and
Wakrah Harbour Service Centre takes the top spot. The lab lets you change m and the request to see the effect.

### 8.6 What to do with real data (design, not built)

**Log from day one**, per request: request details, every garage shown with its position and all six factor
scores, the weights version used, then events: viewed, quote requested, quote accepted, job completed,
rating given, cancelled. Without positions and scores you can neither learn nor evaluate later.

**Measure position bias** with a small randomised experiment (for example, occasionally swap positions 2 and 3)
to estimate the look-chance per position.

**Explore:** occasionally give a promising new garage a visible slot, so the system can learn about garages
with no history (the cold-start problem) instead of reinforcing whoever is already on top.

**A/B test before rollout:** send a random share of requests to the new weights and the rest to the current
ones, and compare booking and completion rates with confidence intervals. Detecting a 2-point change in a
~90% booking rate needs a few thousand requests per group, so pick the metric and sample size before starting.

## 9. Current limitations

- **Synthetic data.** 15 invented garages; real distributions of price, rating and response time will differ.
- **One price per garage.** Real prices depend on the repair, vehicle and parts; a QAR 600 brake job and a
  QAR 600 engine job are not comparable.
- **Straight-line distance.** Haversine ignores roads and Doha traffic; drive time matters more than km.
- **Hand-set weights and thresholds.** They encode reasonable assumptions, not measured customer behaviour.
- **Ratings are taken at face value.** A 5.0★ garage with 3 reviews counts the same as a 4.8★ garage with 900.
- **Binary expertise.** Core vs supported is a coarse signal of real repair quality.
- **Fairness controls only in the lab.** The live app does not yet use the workload penalty from the Evaluation
  Lab, so the same top garages could receive all requests.
- **The simulator assumes customers judge on the same six factors.** Real customers will weigh things the model
  cannot see (brand, word of mouth), so learned weights on real data will fit less cleanly than in the lab.

## 10. How this could evolve with real marketplace data

1. **Per-repair pricing** from historical quotes (median quote per garage × repair × vehicle), replacing the
   single price column.
2. **Rating confidence** in the live app: switch on the Bayesian average already prototyped in the lab.
3. **Learned weights** from real logs, using the position-corrected choice model in the lab; later, add
   features beyond the six factors or move to a learning-to-rank model, keeping explanations per factor.
4. **Travel time** from road-network data instead of straight-line distance.
5. **Live availability and load balancing** — real-time capacity, plus the lab's workload penalty at a λ the
   business chooses.
6. **Offline evaluation and A/B testing** — the lab's metrics, run on historical logs before shipping a new
   weight set, then confirmed with a controlled experiment (section 8.6).
