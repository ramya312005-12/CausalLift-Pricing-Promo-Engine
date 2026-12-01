# CausalLift: Pricing & Promotion Causal Impact Engine

CausalLift is an interactive causal inference and uplift modeling web application that isolates the true incremental impact of pricing and promotional interventions across stores, SKUs, and channels while accounting for selection bias and baseline demand trends.

## Problem Statement
Naive before-and-after or treated-versus-control sales comparisons frequently misstate promotion ROI because discounts are rarely assigned at random and demand shifts naturally over time. CausalLift pairs **2x2 Difference-in-Differences (DiD)** with a **gradient-boosted T-Learner** to separate genuine incremental lift from seasonality and confounding bias.

## Methodology
* **Confounded Panel Simulation:** Generates multi-period store/SKU sales data (`unit_id`, `period`, `is_post`, `treated`, `channel_tier`, `price_sensitivity`, `baseline_demand`, `unit_price`, `units_sold`) with non-random promotion targeting, seasonal cycles, and heterogeneous treatment effects.
* **Difference-in-Differences (DiD):** Estimates the Average Treatment Effect on the Treated ($\text{ATT}$) by subtracting pre-existing baseline gaps and shared post-period time trends from the treated group's observed change.
* **T-Learner Uplift Modeling:** Trains separate `GradientBoostingRegressor` models on treated and control post-period observations to estimate unit-level Conditional Average Treatment Effects ($\text{CATE} = \hat{\mu}_1(x) - \hat{\mu}_0(x)$) and rank units into uplift deciles (`D10` to `D1`).

## Key Features
* **Naive vs. Causal Lift KPIs:** Directly contrasts raw post-promotion sales gaps against DiD causal lift, T-Learner mean CATE, and ground-truth simulated lift.
* **Interactive Counterfactual & Uplift Charts:** Visualizes treated-versus-control time-series trajectories around the promotion start period, uplift decile distributions, and channel-level performance summaries.
* **Live Sensitivity Controls:** Adjust sample size, promotion start period, true base lift, confounding strength, demand noise, and random seed in real time via the Streamlit sidebar.

## Tech Stack
* **Causal Inference & Machine Learning:** `scikit-learn` (`GradientBoostingRegressor`), `NumPy`, `pandas`
* **Dashboard & Visualization:** `Streamlit`, `Plotly`

## Project Structure
```text
CausalLift/
├── app.py              # Main Streamlit + Plotly causal inference & uplift application
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
