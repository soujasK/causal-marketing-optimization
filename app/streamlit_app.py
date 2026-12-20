"""
Fairness-Aware Promotion Targeting: interactive demo.

Recomputes the targeting policies from notebooks/causal_marketing_final.ipynb
for any margin / cost assumption. Data: app/policy_data.csv, exported by the
notebook's appendix (predicted uplift + experiment outcome per customer).

Run locally:  streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA_FILE = Path(__file__).parent / "policy_data.csv"
MODEL_FILE = Path(__file__).parent / "uplift_model.json"
DEFAULT_MARGIN, DEFAULT_COST = 500, 10
GENDERS = ["F", "M", "U"]
AGE_GROUPS = ["0-25", "26-40", "41-60", "61+"]
POLICIES = ["Profit only", "Gender-aware", "Age-aware", "Combined fairness"]
POLICY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
GREY = "#898781"

st.set_page_config(page_title="Fairness-Aware Promotion Targeting", layout="wide")


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    return (df[df["split"] == "validation"].reset_index(drop=True),
            df[df["split"] == "holdout"].reset_index(drop=True))


@st.cache_data
def load_model():
    return json.loads(MODEL_FILE.read_text())


def predict_customer(age, purchase_lines, gender):
    # Logistic Regression T-Learner, using the coefficients exported by the notebook
    model = load_model()
    x = np.array([age, purchase_lines] + [1.0 if gender == g else 0.0 for g in GENDERS])

    def proba(part):
        return 1 / (1 + np.exp(-(part["intercept"] + x @ np.array(part["coef"]))))

    return proba(model["treatment"]), proba(model["control"])


def age_group_of(age):
    return pd.cut([age], bins=[0, 25, 40, 60, 110], labels=AGE_GROUPS, include_lowest=True)[0]


# ----------------------------------------------------------------------------- policy logic
# Mirrors Sections 10-14 of the final notebook.
def select_within_groups(d, group_cols, rate):
    selected = pd.Series(0, index=d.index)
    for _, group in d.groupby(group_cols, observed=True, sort=False):
        chosen = group.nlargest(round(len(group) * rate), "expected_profit")
        selected.loc[chosen.index] = 1
    return selected


def observed_uplift_ci(d):
    t, c = d.loc[d["treatment_flg"] == 1, "target"], d.loc[d["treatment_flg"] == 0, "target"]
    if len(t) == 0 or len(c) == 0:
        return np.nan, np.nan, np.nan
    p1, p0 = t.mean(), c.mean()
    se = np.sqrt(p1 * (1 - p1) / len(t) + p0 * (1 - p0) / len(c))
    u = p1 - p0
    return u * 100, (u - 1.96 * se) * 100, (u + 1.96 * se) * 100


def gap(d, col, sel):
    rates = d.groupby(col)[sel].mean()
    return (rates.max() - rates.min()) * 100


@st.cache_data
def validation_policies(margin, cost):
    val, _ = load_data()
    v = val.copy()
    v["expected_profit"] = v["lr_uplift"] * margin - cost
    v["Profit only"] = (v["expected_profit"] > 0).astype(int)
    rate = round(v["Profit only"].mean(), 4)

    v["Gender-aware"] = select_within_groups(v, "gender", rate)
    v["Combined fairness"] = select_within_groups(v, ["age_group", "gender"], rate)

    budget_n = int(v["Profit only"].sum())
    v["Age-aware"] = select_within_groups(v, "age_group", min(0.5, rate) if rate > 0 else 0)
    remaining = max(budget_n - int(v["Age-aware"].sum()), 0)
    extra = v[v["Age-aware"] == 0].nlargest(remaining, "expected_profit")
    v.loc[extra.index, "Age-aware"] = 1
    return v, rate


@st.cache_data
def policy_summary(margin, cost):
    v, rate = validation_policies(margin, cost)
    base = v.loc[v["Profit only"] == 1, "expected_profit"].sum()
    rows = []
    for p in POLICIES:
        chosen = v[v[p] == 1]
        profit = chosen["expected_profit"].sum()
        rows.append({
            "Policy": p,
            "Customers": len(chosen),
            "Share selected (%)": len(chosen) / len(v) * 100,
            "Model-predicted profit (₹)": profit,
            "Profit retained (%)": profit / base * 100 if base > 0 else np.nan,
            "Gender gap (pp)": gap(v, "gender", p),
            "Age gap (pp)": gap(v, "age_group", p),
        })
    return pd.DataFrame(rows)


@st.cache_data
def budget_curve(margin, cost):
    val, _ = load_data()
    profit = np.sort((val["lr_uplift"] * margin - cost).to_numpy())[::-1]
    cum = np.concatenate([[0], np.cumsum(profit)])
    pct = np.arange(0, 101)
    n = (len(profit) * pct / 100).astype(int)
    return pd.DataFrame({"Customers promoted (%)": pct, "Model-predicted profit (₹ thousand)": cum[n] / 1000})


@st.cache_data
def holdout_results(margin, cost):
    _, hold = load_data()
    _, rate = validation_policies(margin, cost)   # target rate is fixed on validation
    h = hold.copy()
    h["expected_profit"] = h["lr_uplift"] * margin - cost
    h["Profit only"] = (h["expected_profit"] > 0).astype(int)
    h["Combined fairness"] = select_within_groups(h, ["age_group", "gender"], rate) if rate > 0 else 0

    rand = observed_uplift_ci(h)
    rows = [{"Policy": "Random targeting", "Customers": len(h), "Uplift (pp)": rand[0],
             "CI low": rand[1], "CI high": rand[2], "Outcome-based profit (₹)": np.nan,
             "Gender gap (pp)": np.nan, "Age gap (pp)": np.nan}]
    for p in ["Profit only", "Combined fairness"]:
        chosen = h[h[p] == 1]
        u, lo, hi = observed_uplift_ci(chosen)
        n = len(chosen)
        rows.append({"Policy": p, "Customers": n, "Uplift (pp)": u, "CI low": lo, "CI high": hi,
                     "Outcome-based profit (₹)": u / 100 * n * margin - n * cost if n else np.nan,
                     "Gender gap (pp)": gap(h, "gender", p), "Age gap (pp)": gap(h, "age_group", p)})
    res = pd.DataFrame(rows)

    # Bootstrap the policy differences (resample customers, recompute uplift)
    rng = np.random.default_rng(42)
    T, Y = h["treatment_flg"].to_numpy(), h["target"].to_numpy()
    P, C = h["Profit only"].to_numpy() == 1, h["Combined fairness"].to_numpy() == 1

    def up(t, y, m=None):
        if m is not None:
            t, y = t[m], y[m]
        return y[t == 1].mean() - y[t == 0].mean()

    diffs = {"Profit only − random": [], "Combined − random": [], "Combined − profit only": []}
    if P.sum() > 50 and C.sum() > 50:
        for _ in range(1000):
            idx = rng.integers(0, len(h), len(h))
            t, y = T[idx], Y[idx]
            base, up_p, up_c = up(t, y), up(t, y, P[idx]), up(t, y, C[idx])
            diffs["Profit only − random"].append((up_p - base) * 100)
            diffs["Combined − random"].append((up_c - base) * 100)
            diffs["Combined − profit only"].append((up_c - up_p) * 100)
    u = dict(zip(res["Policy"], res["Uplift (pp)"]))
    point = {"Profit only − random": u["Profit only"] - u["Random targeting"],
             "Combined − random": u["Combined fairness"] - u["Random targeting"],
             "Combined − profit only": u["Combined fairness"] - u["Profit only"]}
    comp = pd.DataFrame([{"Comparison": k, "Difference (pp)": point[k],
                          "CI low": np.percentile(v, 2.5) if v else np.nan,
                          "CI high": np.percentile(v, 97.5) if v else np.nan} for k, v in diffs.items()])
    return res, comp


# ----------------------------------------------------------------------------- page
st.title("Fairness-Aware Promotion Targeting")
st.markdown(
    "Who should receive a promotion, and what does it cost to target **fairly** across gender and age? "
    "Built on a randomized experiment with 200,039 retail customers (X5 RetailHero). "
    "Predicted uplift comes from a Logistic Regression T-Learner; observed uplift uses real experiment outcomes."
)

with st.sidebar:
    st.header("Assumptions")
    def reset_defaults():
        st.session_state["margin"] = DEFAULT_MARGIN
        st.session_state["cost"] = DEFAULT_COST

    margin = st.slider("Margin per incremental purchase (₹)", 100, 1000, DEFAULT_MARGIN, 50, key="margin")
    cost = st.slider("Cost per promotion (₹)", 1, 50, DEFAULT_COST, 1, key="cost")
    policy = st.radio("Policy to inspect", POLICIES, index=3)
    st.caption(
        f"A customer is profitable to promote when predicted uplift > cost ÷ margin "
        f"= **{cost / margin * 100:.2f} pp**."
    )
    st.button("Reset to project defaults (₹500 / ₹10)", on_click=reset_defaults)
    st.divider()
    st.caption(
        "All ₹ values are **estimates under assumed economics**, not realized retailer profit. "
        "pp = percentage points."
    )

is_default = margin == DEFAULT_MARGIN and cost == DEFAULT_COST
val, _ = load_data()
summary = policy_summary(margin, cost)
_, rate = validation_policies(margin, cost)

if rate == 0:
    st.warning("Under these assumptions no customer has positive predicted profit, so every policy promotes nobody. "
               "Lower the cost or raise the margin.")
    st.stop()

# --- KPI row for the selected policy
row = summary.set_index("Policy").loc[policy]
k1, k2 = st.columns(2)
k3, k4 = st.columns(2)
k1.metric("Customers promoted (validation)", f"{int(row['Customers']):,}")
k2.metric("Model-predicted profit", f"₹{row['Model-predicted profit (₹)'] / 1000:,.1f}k")
k3.metric("Gender selection gap", f"{row['Gender gap (pp)']:.1f} pp")
k4.metric("Age selection gap", f"{row['Age gap (pp)']:.1f} pp")
st.caption(f"**{policy}** promotes {row['Share selected (%)']:.1f}% of validation customers and keeps "
           f"{row['Profit retained (%)']:.1f}% of the profit-only policy's model-predicted profit.")

st.divider()

# --- 0. Score a single customer
st.subheader("Score a customer")
model = load_model()
pct = model["purchase_lines_percentiles"]
c_in, c_out = st.columns([1, 2])
with c_in:
    age_unknown = st.checkbox("Age unknown", value=False)
    age_input = st.number_input("Age", min_value=0, max_value=110, value=45, step=1, disabled=age_unknown)
    age = model["age_fill"] if age_unknown else float(age_input)
    lines = st.number_input(
        "Past purchase lines (Nov 2018 – Mar 2019)", min_value=1, max_value=3000, value=int(pct["50"]), step=1,
        help=f"Training customers: median {pct['50']:.0f}, middle half {pct['25']:.0f}–{pct['75']:.0f}, "
             f"99th percentile {pct['99']:.0f}. One basket with 5 products = 5 lines.")
    gender = st.radio("Gender", GENDERS, horizontal=True, index=0,
                      format_func=lambda g: {"F": "F", "M": "M", "U": "U (unknown)"}[g])

p1, p0 = predict_customer(age, lines, gender)
uplift = p1 - p0
exp_profit = uplift * margin - cost
group = age_group_of(age)

# Would each policy promote this customer? (Compare with the validation customers' cut-offs.)
v_pol, _ = validation_policies(margin, cost)
uplift_pct = (val["lr_uplift"] < uplift).mean() * 100
cell = v_pol[(v_pol["age_group"] == group) & (v_pol["gender"] == gender)]
cell_selected = cell.loc[cell["Combined fairness"] == 1, "expected_profit"]
combined_yes = len(cell_selected) > 0 and exp_profit >= cell_selected.min()

with c_out:
    m1, m2 = st.columns(2)
    m3, m4 = st.columns(2)
    m1.metric("P(buy) if promoted", f"{p1:.1%}")
    m2.metric("P(buy) if not promoted", f"{p0:.1%}")
    m3.metric("Predicted uplift", f"{uplift * 100:+.2f} pp")
    m4.metric("Predicted profit", f"{'−' if exp_profit < 0 else '+'}₹{abs(exp_profit):.2f}")
    st.caption(f"Predicted uplift is higher than **{uplift_pct:.0f}%** of validation customers. "
               f"Promoting breaks even at **{cost / margin * 100:.2f} pp** uplift (₹{cost} cost ÷ ₹{margin} margin).")

    d1, d2 = st.columns(2)
    with d1:
        if exp_profit > 0:
            st.success("**Profit only:** promote. Predicted uplift is above the break-even level.")
        else:
            st.info("**Profit only:** don't promote. Predicted uplift is below the break-even level.")
    with d2:
        if combined_yes:
            st.success(f"**Combined fairness:** promote. In the top {rate:.0%} of the {group} / {gender} group.")
        else:
            st.info(f"**Combined fairness:** don't promote. Below the top {rate:.0%} of the {group} / {gender} group.")

    notes = ["These are **model estimates**: a customer's own uplift can never be observed."]
    if age_unknown:
        notes.append(f"Unknown age is replaced with the training median ({model['age_fill']:.0f}), as in the model.")
    if group == "0-25":
        notes.append("For ages 0–25 the model **under-predicts** uplift (predicted ≈1.2 pp vs observed ≈5.4 pp "
                     "on validation), so the true effect is likely higher than shown.")
    if lines > pct["99"]:
        notes.append("Purchase lines are above the 99th percentile of training customers, so the "
                     "prediction is an extrapolation.")
    st.caption(" ".join(notes))

st.divider()

# --- 1. Profit vs budget
left, right = st.columns(2)
with left:
    st.subheader("1 · Profit vs promotion budget")
    curve = budget_curve(margin, cost)
    best = curve.loc[curve["Model-predicted profit (₹ thousand)"].idxmax()]
    line = alt.Chart(curve).mark_line(color=POLICY_COLORS[0], strokeWidth=2).encode(
        x=alt.X("Customers promoted (%):Q", title="Customers promoted (% of validation, best first)"),
        y=alt.Y("Model-predicted profit (₹ thousand):Q"),
    )
    hover = alt.selection_point(fields=["Customers promoted (%)"], nearest=True, on="pointerover", empty=False)
    points = alt.Chart(curve).mark_circle(size=70, color=POLICY_COLORS[0]).encode(
        x="Customers promoted (%):Q", y="Model-predicted profit (₹ thousand):Q",
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("Customers promoted (%):Q"),
                 alt.Tooltip("Model-predicted profit (₹ thousand):Q", format=",.1f")],
    ).add_params(hover)
    rule = alt.Chart(pd.DataFrame({"x": [rate * 100]})).mark_rule(color=GREY, strokeDash=[5, 4]).encode(x="x:Q")
    st.altair_chart((line + points + rule).properties(height=320), use_container_width=True)
    st.caption(
        f"Profit peaks when about **{rate:.1%}** of customers are promoted (dashed line). "
        "Beyond that, each extra customer is predicted to cost more than they return. "
        "This curve is entirely model-based."
    )

# --- 2. Profit-fairness trade-off
with right:
    st.subheader("2 · Profit–fairness trade-off")
    trade = summary.assign(**{"Largest gap (pp)": summary[["Gender gap (pp)", "Age gap (pp)"]].max(axis=1),
                              "Profit (₹ thousand)": summary["Model-predicted profit (₹)"] / 1000})
    scatter = alt.Chart(trade).mark_circle(size=220, stroke="#fcfcfb", strokeWidth=2, opacity=1).encode(
        x=alt.X("Largest gap (pp):Q", title="Largest selection gap across gender or age (pp)",
                scale=alt.Scale(domain=[-5, 100])),
        y=alt.Y("Profit (₹ thousand):Q", title="Model-predicted profit (₹ thousand)", scale=alt.Scale(zero=False)),
        color=alt.Color("Policy:N", scale=alt.Scale(domain=POLICIES, range=POLICY_COLORS), legend=None),
        tooltip=["Policy", alt.Tooltip("Customers:Q", format=","),
                 alt.Tooltip("Profit (₹ thousand):Q", format=",.1f"),
                 alt.Tooltip("Profit retained (%):Q", format=".1f"),
                 alt.Tooltip("Gender gap (pp):Q", format=".1f"), alt.Tooltip("Age gap (pp):Q", format=".1f")],
    )
    labels = alt.Chart(trade).mark_text(align="left", dx=12, fontSize=12, color="#52514e").encode(
        x="Largest gap (pp):Q", y="Profit (₹ thousand):Q", text="Policy:N")
    st.altair_chart((scatter + labels).properties(height=320), use_container_width=True)
    st.caption(
        "Each single-attribute policy fixes its own attribute but not the other; only combined fairness "
        "closes both gaps. The cost is measured with the model's own predictions, and the model under-predicts "
        "uplift for customers aged 0–25."
    )

# --- 3. Selection rates by group
st.subheader("3 · Who gets the promotion?")
v, _ = validation_policies(margin, cost)
rate_rows = []
for col, order in [("gender", GENDERS), ("age_group", AGE_GROUPS)]:
    for p in POLICIES:
        r = v.groupby(col)[p].mean().reindex(order) * 100
        for g, val_ in r.items():
            rate_rows.append({"Attribute": "Gender" if col == "gender" else "Age group",
                              "Group": g, "Policy": p, "Selected (%)": val_})
rates = pd.DataFrame(rate_rows)
g1, g2 = st.columns([3, 4])
for container, attr, order in [(g1, "Gender", GENDERS), (g2, "Age group", AGE_GROUPS)]:
    chart = alt.Chart(rates[rates["Attribute"] == attr]).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Group:N", sort=order, title=attr, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Policy:N", sort=POLICIES),
        y=alt.Y("Selected (%):Q", scale=alt.Scale(domain=[0, 100]), title="Customers selected (%)"),
        color=alt.Color("Policy:N", scale=alt.Scale(domain=POLICIES, range=POLICY_COLORS),
                        legend=alt.Legend(orient="top", title=None)),
        opacity=alt.condition(alt.datum.Policy == policy, alt.value(1), alt.value(0.35)),
        tooltip=["Policy", "Group", alt.Tooltip("Selected (%):Q", format=".1f")],
    ).properties(height=300)
    container.altair_chart(chart, use_container_width=True)
st.caption(
    f"The highlighted bars are the policy chosen in the sidebar (**{policy}**). The fairness criterion is "
    "demographic parity of selection rates, which is one definition among several. `U` is the dataset's "
    "undocumented gender category."
)

# --- 4. Holdout
st.divider()
st.subheader("4 · Final holdout result (40,008 customers never used for modelling)")
if not is_default:
    st.info(
        "You changed the assumptions, so the holdout numbers below are **exploratory**. The pre-specified "
        "evaluation uses ₹500 / ₹10. Checking the holdout under many settings and picking the best is a form of tuning."
    )
res, comp = holdout_results(margin, cost)
h1, h2 = st.columns(2)
with h1:
    bars = alt.Chart(res).mark_bar(size=46, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Policy:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Uplift (pp):Q", title="Observed uplift among selected customers (pp)"),
        color=alt.Color("Policy:N", scale=alt.Scale(domain=["Random targeting", "Profit only", "Combined fairness"],
                                                    range=[GREY, POLICY_COLORS[0], POLICY_COLORS[3]]), legend=None),
        tooltip=["Policy", alt.Tooltip("Customers:Q", format=","), alt.Tooltip("Uplift (pp):Q", format=".2f"),
                 alt.Tooltip("CI low:Q", format=".2f"), alt.Tooltip("CI high:Q", format=".2f")],
    )
    errs = alt.Chart(res).mark_errorbar(ticks=True, color="#0b0b0b").encode(
        x=alt.X("Policy:N", sort=None), y=alt.Y("CI low:Q", title=""), y2="CI high:Q")
    st.altair_chart((bars + errs).properties(height=300), use_container_width=True)
with h2:
    dots = alt.Chart(comp).mark_point(filled=True, size=120, color=POLICY_COLORS[0]).encode(
        y=alt.Y("Comparison:N", sort=None, title=None),
        x=alt.X("Difference (pp):Q", title="Difference in observed uplift (pp), 95% bootstrap CI"),
        tooltip=["Comparison", alt.Tooltip("Difference (pp):Q", format="+.2f"),
                 alt.Tooltip("CI low:Q", format="+.2f"), alt.Tooltip("CI high:Q", format="+.2f")],
    )
    ci_lines = alt.Chart(comp).mark_rule(strokeWidth=3, color=POLICY_COLORS[0]).encode(
        y=alt.Y("Comparison:N", sort=None), x="CI low:Q", x2="CI high:Q")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#52514e").encode(x="x:Q")
    st.altair_chart((ci_lines + dots + zero).properties(height=300), use_container_width=True)

table = res.copy()
for c in ["Uplift (pp)", "CI low", "CI high", "Gender gap (pp)", "Age gap (pp)"]:
    table[c] = table[c].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
table["Outcome-based profit (₹)"] = res["Outcome-based profit (₹)"].map(lambda x: "" if pd.isna(x) else f"₹{x:,.0f}")
table["Customers"] = res["Customers"].map("{:,}".format)
st.dataframe(table, hide_index=True, use_container_width=True)
st.caption(
    "Both policies beat random targeting when their CI stays right of zero. If the "
    "**Combined − profit only** interval crosses zero, the data cannot tell the two policies apart, so neither is "
    "shown to be better. Outcome-based profit = observed uplift × customers × margin − customers × cost. "
    "It uses real outcomes, but the ₹ assumptions are illustrative."
)

with st.expander("Method and limitations"):
    st.markdown(
        """
- **Data:** X5 RetailHero randomized experiment (treatment = promotion, target = purchase). Customer split:
  train 128,024 / validation 32,007 / holdout 40,008. All policies are set on validation; the holdout is only scored.
- **Model:** Logistic Regression T-Learner on age, purchase history volume and gender. Predicted uplift =
  P(buy | promoted) − P(buy | not promoted).
- **Policies:** *Profit only* promotes everyone with positive predicted profit. *Gender-aware* and
  *Combined fairness* select that same share inside every gender (or age × gender) group. *Age-aware* selects
  at least 50% of every age group, then fills the same budget by predicted profit.
- **Limitations:** ₹ assumptions are illustrative. Individual uplift is never observed. Results come from one
  data split. Demographic parity does not guarantee equal benefit. Pre-campaign timing of the purchase history
  relies on the dataset documentation.
- Full analysis: `notebooks/causal_marketing_final.ipynb` in the repository.
        """
    )
