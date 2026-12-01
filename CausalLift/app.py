import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor

st.set_page_config(
    page_title="CausalLift — Pricing & Promo Causal Engine",
    layout="wide",
)


@st.cache_data
def generate_promo_dataset(
    n_units: int = 600,
    n_periods: int = 12,
    promo_period: int = 7,
    true_effect: float = 18.0,
    confounding_strength: float = 0.65,
    noise_std: float = 6.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate panel sales data with confounding, seasonality, and heterogeneous promo lift."""
    rng = np.random.default_rng(seed)

    unit_ids = np.arange(n_units)
    price_sensitivity = rng.uniform(0.2, 1.5, size=n_units)
    baseline_demand = rng.uniform(45.0, 120.0, size=n_units)
    channel_tier = rng.choice(
        ["Core Retail", "Online", "Value Channel"],
        size=n_units,
        p=[0.45, 0.35, 0.20],
    )
    tier_boost = np.where(
        channel_tier == "Online",
        8.0,
        np.where(channel_tier == "Core Retail", 4.0, -3.0),
    )

    # Confounded treatment assignment: higher baseline/sensitivity units are more likely to get promos
    propensity_score = (
        0.35
        + confounding_strength
        * ((baseline_demand - baseline_demand.mean()) / baseline_demand.std())
        * 0.25
        + confounding_strength
        * ((price_sensitivity - price_sensitivity.mean()) / price_sensitivity.std())
        * 0.20
    )
    prob_treated = np.clip(propensity_score, 0.08, 0.92)
    is_treated = rng.binomial(1, prob_treated, size=n_units)

    rows = []
    for t in range(1, n_periods + 1):
        is_post = int(t >= promo_period)
        seasonality = 10.0 * np.sin(2 * np.pi * t / n_periods) + 1.5 * t
        promo_active = ((is_treated == 1) & (is_post == 1)).astype(int)

        # Heterogeneous true treatment effect (CATE): stronger for price-sensitive units
        cate = true_effect * (0.55 + 0.75 * (price_sensitivity / price_sensitivity.max()))
        discount_pct = np.where(promo_active == 1, rng.uniform(0.10, 0.30, size=n_units), 0.0)
        unit_price = np.round(50.0 * (1.0 - discount_pct), 2)

        noise = rng.normal(0.0, noise_std, size=n_units)
        units_sold = (
            baseline_demand
            + tier_boost
            + seasonality
            - 6.0 * price_sensitivity * discount_pct * 10
            + promo_active * cate
            + noise
        )
        units_sold = np.maximum(units_sold, 1.0)
        revenue = units_sold * unit_price

        for i in range(n_units):
            rows.append(
                {
                    "unit_id": int(unit_ids[i]),
                    "period": t,
                    "is_post": is_post,
                    "treated": int(is_treated[i]),
                    "promo_active": int(promo_active[i]),
                    "channel_tier": channel_tier[i],
                    "price_sensitivity": round(float(price_sensitivity[i]), 3),
                    "baseline_demand": round(float(baseline_demand[i]), 2),
                    "unit_price": float(unit_price[i]),
                    "discount_pct": round(float(discount_pct[i]), 3),
                    "units_sold": round(float(units_sold[i]), 2),
                    "revenue": round(float(revenue[i]), 2),
                    "true_cate": round(float(cate[i]), 2),
                }
            )

    return pd.DataFrame(rows)


def compute_did_ate(df: pd.DataFrame, outcome_col: str = "units_sold") -> float:
    """Estimate Average Treatment Effect on the Treated via 2x2 Difference-in-Differences."""
    t_post = df[(df["treated"] == 1) & (df["is_post"] == 1)][outcome_col].mean()
    t_pre = df[(df["treated"] == 1) & (df["is_post"] == 0)][outcome_col].mean()
    c_post = df[(df["treated"] == 0) & (df["is_post"] == 1)][outcome_col].mean()
    c_pre = df[(df["treated"] == 0) & (df["is_post"] == 0)][outcome_col].mean()
    return float((t_post - t_pre) - (c_post - c_pre))


def estimate_t_learner_uplift(df: pd.DataFrame) -> pd.DataFrame:
    """Fit a T-Learner using post-period data to estimate individual/unit CATE."""
    post_df = df[df["is_post"] == 1].copy()
    feature_cols = ["period", "price_sensitivity", "baseline_demand", "unit_price"]
    X = post_df[feature_cols]

    treated_mask = post_df["treated"] == 1
    control_mask = post_df["treated"] == 0

    model_t = GradientBoostingRegressor(random_state=42, max_depth=3, n_estimators=80)
    model_c = GradientBoostingRegressor(random_state=42, max_depth=3, n_estimators=80)

    model_t.fit(X[treated_mask], post_df.loc[treated_mask, "units_sold"])
    model_c.fit(X[control_mask], post_df.loc[control_mask, "units_sold"])

    post_df["pred_mu1"] = model_t.predict(X)
    post_df["pred_mu0"] = model_c.predict(X)
    post_df["estimated_cate"] = post_df["pred_mu1"] - post_df["pred_mu0"]
    post_df["uplift_decile"] = pd.qcut(
        post_df["estimated_cate"],
        q=10,
        labels=[f"D{i}" for i in range(10, 0, -1)],
    )
    return post_df


st.title("CausalLift: Pricing & Promotion Causal Impact Engine")
st.caption(
    "Separates true incremental promotion lift from baseline seasonality and selection bias using Difference-in-Differences and T-Learner uplift modeling."
)

# Sidebar controls
st.sidebar.header("Simulation & Model Settings")
seed = st.sidebar.number_input("Random Seed", min_value=1, max_value=9999, value=42)
n_units = st.sidebar.slider("Stores / SKUs", min_value=200, max_value=1200, value=600, step=100)
promo_period = st.sidebar.slider("Promotion Start Period", min_value=3, max_value=10, value=7)
true_effect = st.sidebar.slider(
    "True Base Promo Lift (Units)",
    min_value=0.0,
    max_value=40.0,
    value=18.0,
    step=2.0,
)
confounding_strength = st.sidebar.slider(
    "Selection Bias / Confounding",
    min_value=0.0,
    max_value=1.0,
    value=0.65,
    step=0.05,
)
noise_std = st.sidebar.slider(
    "Demand Noise (Std Dev)",
    min_value=1.0,
    max_value=15.0,
    value=6.0,
    step=1.0,
)

df = generate_promo_dataset(
    n_units=n_units,
    promo_period=promo_period,
    true_effect=true_effect,
    confounding_strength=confounding_strength,
    noise_std=noise_std,
    seed=int(seed),
)

# Naive vs. DiD calculations
post_treated = df[(df["treated"] == 1) & (df["is_post"] == 1)]["units_sold"].mean()
post_control = df[(df["treated"] == 0) & (df["is_post"] == 1)]["units_sold"].mean()
naive_gap = float(post_treated - post_control)
did_ate = compute_did_ate(df, outcome_col="units_sold")
post_uplift_df = estimate_t_learner_uplift(df)
mean_cate = float(post_uplift_df["estimated_cate"].mean())

# Top KPI row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Naive Post-Promo Gap", f"{naive_gap:+.2f} units")
col2.metric("DiD Causal Lift (ATT)", f"{did_ate:+.2f} units", delta=f"{did_ate - naive_gap:+.2f} vs naive")
col3.metric("T-Learner Mean CATE", f"{mean_cate:+.2f} units")
col4.metric("True Simulated Base Lift", f"{true_effect:+.2f} units")

# Trend comparison chart
trend_df = (
    df.groupby(["period", "treated"], as_index=False)["units_sold"]
    .mean()
    .assign(Group=lambda d: np.where(d["treated"] == 1, "Treated (Promo)", "Control (No Promo)"))
)

fig_trend = go.Figure()
for group_name, color in [("Treated (Promo)", "#2563EB"), ("Control (No Promo)", "#64748B")]:
    sub = trend_df[trend_df["Group"] == group_name]
    fig_trend.add_trace(
        go.Scatter(
            x=sub["period"],
            y=sub["units_sold"],
            mode="lines+markers",
            name=group_name,
            line=dict(color=color, width=3),
        )
    )

fig_trend.add_vline(
    x=promo_period,
    line_dash="dash",
    line_color="#DC2626",
    annotation_text="Promo Start",
    annotation_position="top right",
)
fig_trend.update_layout(
    title="Average Units Sold Over Time: Treated vs. Control",
    xaxis_title="Time Period",
    yaxis_title="Mean Units Sold",
    height=380,
)
st.plotly_chart(fig_trend, use_container_width=True)

# Uplift decile chart & channel breakdown
decile_summary = (
    post_uplift_df.groupby("uplift_decile", observed=False, as_index=False)["estimated_cate"]
    .mean()
)

fig_uplift = go.Figure()
fig_uplift.add_trace(
    go.Bar(
        x=decile_summary["uplift_decile"],
        y=decile_summary["estimated_cate"],
        marker_color="#0D9488",
        name="Estimated CATE",
    )
)
fig_uplift.update_layout(
    title="T-Learner Estimated Uplift by Decile (D10 = Highest Predicted Lift)",
    xaxis_title="Uplift Decile",
    yaxis_title="Estimated Incremental Units",
    height=360,
)
st.plotly_chart(fig_uplift, use_container_width=True)

channel_summary = (
    post_uplift_df.groupby("channel_tier", as_index=False)[["units_sold", "estimated_cate", "true_cate"]]
    .mean()
    .round(2)
)
st.subheader("Channel-Level Lift Summary (Post-Period)")
st.dataframe(channel_summary, use_container_width=True)

with st.expander("Inspect Sample Simulated Panel Data"):
    st.dataframe(df.head(25), use_container_width=True)