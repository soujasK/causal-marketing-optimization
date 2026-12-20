# Causal Marketing & Fairness-Aware Decision Optimization

**Whom should a retailer send a promotion to, and what does it cost to do that fairly?**

This project uses a randomized promotional experiment (X5 RetailHero, 200,039 customers and 45.8 M purchase lines) to:

- measure the causal effect of a promotion,
- build uplift models that rank customers by how much the promotion changes their behaviour,
- turn those predictions into a profit-maximising targeting policy,
- measure the policy's gender and age disparities, and the cost of removing them,
- evaluate the final policies once, on an untouched customer holdout.

The full analysis is in **one notebook: [`notebooks/causal_marketing_final.ipynb`](notebooks/causal_marketing_final.ipynb)**.

---

## Key results

| | Result |
|---|---|
| Average causal effect of the promotion | **+3.32 pp** purchase rate (95% CI 2.90 to 3.75; p ≈ 7 × 10⁻⁵³) |
| Top-20% targeting, Logistic Regression T-Learner (validation) | **+6.16 pp** observed uplift (CI 3.72 to 8.59) |
| Top-20% targeting, Gradient Boosting T-Learner (validation) | +4.62 pp (CI 2.18 to 7.06) |
| Top-20% targeting, X-Learner (validation) | +6.36 pp (CI 3.91 to 8.81) |
| 5-fold cross-validation (160k customers, pooled) | LR **+6.95 pp**, X-Learner +6.47 pp, GB +5.55 pp. **LR beats GB by +1.41 pp (CI 0.26 to 2.57)**; LR vs X-Learner is not significant |
| Qini coefficient, 5-fold CV (whole ranking) | LR **0.26**, X-Learner 0.21, GB 0.15; every model above random in all 5 folds |
| Combined age–gender fairness | Selection gaps from **≈21 pp (gender) / ≈69 pp (age)** to **≈0**, keeping **90.7%** of model-predicted profit |
| Final holdout, profit-only policy | **+4.18 pp** uplift (CI 3.01 to 5.35); **+0.86 pp** better than random (CI 0.24 to 1.47) |
| Final holdout, combined-fairness policy | **+4.46 pp** uplift (CI 3.29 to 5.63); **+1.14 pp** better than random (CI 0.51 to 1.74) |
| Combined fairness vs profit-only (holdout) | +0.28 pp (CI −0.32 to +0.85): **no detectable difference** |

**pp** means percentage points (63.6% − 60.3% = 3.3 pp). Every ₹ figure uses *illustrative* assumptions (₹500 margin per extra purchase, ₹10 per promotion). None of them is realized retailer profit.

---

## Business problem

Sending a promotion costs money, and many customers would buy anyway. A model that predicts *who will buy* tends to target exactly those customers. The question that matters for spending is **"whose purchase does the promotion cause?"**:

> uplift(customer) = P(buy | promoted) − P(buy | not promoted)

Uplift is never observed for an individual. But because the promotion was **randomly assigned**, the treated − control difference *within any group of customers* is an unbiased estimate of the effect in that group. That is how every model and policy here is evaluated.

## Dataset

[X5 RetailHero Uplift Modeling](https://ods.ai/competitions/x5-retailhero-uplift-modeling) (not included in this repository; place the CSVs in `data/raw/`):

| File | Content |
|---|---|
| `uplift_train.csv` | 200,039 customers: `treatment_flg`, `target` |
| `clients.csv` | age, gender (F / M / U), loyalty-card dates |
| `purchases.csv` | 45.8 M product lines, 2018-11-21 to 2019-03-18 (4.4 GB) |
| `products.csv` | product hierarchy, brand, own-brand and alcohol flags |

## Methodology

1. **Data cleaning.** Invalid ages (below 0 or above 110) are set to missing and imputed with the *training* median. `U` gender is kept as its own category.
2. **Leakage control.** Only purchase history from before 2019-03-19 is used. `first_redeem_date`, which runs to 2019-11-20, can contain post-campaign information and is excluded.
3. **Splits.** Customer-level, stratified: train 128,024 / validation 32,007 / final holdout 40,008.
4. **Checking the randomization.** Groups are 50/50, and all standardized mean differences are below 0.006. A two-proportion z-test and CIs measure the average effect.
5. **Feature engineering.** One DuckDB query over the 4.4 GB file builds 22 customer features: volume, recency, per-transaction spend and product mix. `purchase_sum` repeats on every line of a basket, so spend is computed per transaction to avoid double counting.
6. **Uplift models.** Two T-Learners (one model for treated customers, one for control): Logistic Regression on 5 features and HistGradientBoosting on 22. Also an **X-Learner**, an uplift-specific meta-learner implemented step by step in scikit-learn. Random Forest, CatBoost and an S-Learner were also explored.
7. **Model selection by uplift, not accuracy.** Observed uplift in the top 20%, by predicted-uplift quintile and as Qini curves, with bootstrap CIs for the differences between models. Then a **5-fold stratified cross-validation** on the 160k development customers checks that the result isn't an accident of one split. The holdout is not touched.
8. **Profit optimization.** Promote a customer when predicted uplift × ₹500 − ₹10 > 0.
9. **Fairness.** Demographic parity of selection rates by gender, by age group and across age × gender cells, with the profit cost of each constraint.
10. **Final holdout.** The policies are fixed on validation and applied once, with bootstrap CIs for each policy vs random and for the direct policy-vs-policy comparison.

## Models and evaluation

| Model | Purchase-prediction accuracy | Top-20% uplift, validation | Top-20% uplift, 5-fold CV (pooled) |
|---|---|---|---|
| Logistic Regression T-Learner (5 features) | 68.0–68.2% | +6.16 pp | **+6.95 pp** [5.86, 8.05] |
| Gradient Boosting T-Learner (22 features) | 71.2–71.4% | +4.62 pp | +5.55 pp [4.45, 6.64] |
| X-Learner (GB, 22 features) | — | +6.36 pp | +6.47 pp [5.38, 7.56] |
| Random targeting | — | +3.32 pp | +3.32 pp |

- **Richer features improved *accuracy* but made *uplift ranking* worse.** On one validation split the LR − GB difference was not significant (+1.54 pp, CI −1.09 to +4.14). With 5-fold cross-validation over 5× the data it is: **+1.41 pp, CI +0.26 to +2.57**, and LR wins in 4 of 5 folds.
- **The X-Learner** learns the treatment effect directly instead of subtracting two purchase models. It recovers most of GB's gap (+0.92 pp over the GB T-Learner, CI −0.12 to +1.98) but does not beat LR (+0.49 pp in LR's favour, CI −0.53 to +1.54).
- The simple LR model is therefore kept. It ranks at least as well as anything tried, and is the easiest to explain.
- **Qini curves** check the whole ranking, not just the 20% cut-off. Mean Qini coefficient across the 5 folds: LR 0.26, X-Learner 0.21, GB 0.15 (LR higher than GB in 4 of 5 folds). The X-Learner is slightly ahead in the first 10%; LR leads from about 15% on. Fold-to-fold variation is large, so no significance is claimed for the Qini differences.
- Every model's top 20% beat random targeting in all 5 folds. In a separate selective-classification experiment, GB reached 86.21% accuracy on the 39.43% of customers it was most confident about (the majority-class baseline on those customers was 78.5%). That is not overall accuracy.

## Optimization and fairness (validation)

| Policy | Customers | Model-predicted profit | Profit retained | Gender gap | Age gap |
|---|---|---|---|---|---|
| Profit only | 22,224 (69.4%) | ₹249,704 | 100% | 20.9 pp | 68.6 pp |
| Gender-aware | 22,222 | ₹246,892 | 98.9% | 0.0 pp | 75.9 pp |
| Age-aware (≥50% per age group) | 22,224 | ₹247,418 | 99.1% | 19.9 pp | 39.5 pp |
| Combined age × gender parity | 22,223 | ₹226,498 | 90.7% | 0.0 pp | 0.0 pp |

- Fixing one attribute can worsen another: gender parity alone *widened* the age gap.
- The model under-predicts uplift for customers aged 0–25 (predicted 1.2 pp, observed 5.4 pp), so part of the age disparity may be a model artefact.
- Demographic parity is one fairness definition among several, not a guarantee of fairness.

## Final holdout results (40,008 customers, used once)

| Metric | Profit-only | Combined fairness |
|---|---|---|
| Customers selected | 27,572 | 27,780 |
| Observed uplift | +4.18 pp [3.01, 5.35] | +4.46 pp [3.29, 5.63] |
| Advantage over random (+3.32 pp) | +0.86 pp [0.24, 1.47] | +1.14 pp [0.51, 1.74] |
| Outcome-based estimated profit | ₹300,675 [₹141k, ₹463k] | ₹341,633 [₹184k, ₹505k] |
| Gender / age selection gap | 21.4 / 69.7 pp | 0.0 / 0.0 pp |

Both policies beat random targeting. The direct comparison between them is not significant, and 5-fold cross-validation agrees: pooled, the two policies differ by −0.01 pp (CI −0.27 to +0.27). They share 87% of their selected customers and select different numbers of customers, so the ₹ difference between them should not be read as a gain.

## Visualizations (in the notebook)

The notebook contains these charts:

1. Purchase rate, promotion vs control
2. Observed uplift by predicted-uplift quintile
3. Top-20% uplift: LR vs GB vs X-Learner vs random
4. Top-20% uplift in each cross-validation fold
5. Qini curves for the three models (mean of 5 folds)
6. Model-predicted profit vs promotion budget
7. Selection rates by gender and by age under four policies
8. Profit–fairness trade-off
9. Holdout uplift and bootstrap CIs for the policy comparisons

## Assumptions and limitations

- The ₹500 margin and ₹10 cost are illustrative, and no ₹ value is realized profit.
- That the purchase history comes before the campaign relies on the dataset documentation, because the send date is not in the data.
- Individual uplift is unobservable, so models are evaluated on groups.
- There is one final holdout. Model comparisons were re-checked with 5-fold CV, whose pooled intervals hold the fitted selections fixed and are slightly optimistic.
- The X-Learner was evaluated on validation and CV only, not on the holdout, because it was added after the holdout had been scored. Its outcome models are not cross-fitted. Causal forests were not evaluated.
- Qini curves were computed on cross-validation folds only, not on the holdout, and have no confidence intervals.
- Fairness is measured only as demographic parity of selection. `U` gender's meaning is undocumented, and 0.28% of ages are imputed.


## Reproduce

```bash
git clone https://github.com/soujasK/causal-marketing-optimization.git && cd causal-marketing-optimization
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# download the RetailHero CSVs into data/raw/
jupyter notebook notebooks/causal_marketing_final.ipynb   # Kernel -> Restart & Run All
```

The first run builds `data/processed/customer_features.parquet` from the 4.4 GB purchases file, which takes about 1–2 minutes with DuckDB. Later runs reuse it, and a full run takes under a minute. All randomness uses `random_state = 42`.

## Interactive demo

[`app/streamlit_app.py`](app/streamlit_app.py) is a one-page Streamlit app. Adjust the ₹ margin and promotion cost, and it recomputes all four policies live: the profit-vs-budget curve, the profit–fairness trade-off, selection rates by gender and age, and the holdout results with bootstrap CIs. A **"Score a customer"** panel takes age, past purchase lines and gender, and returns P(buy) with and without the promotion, the predicted uplift, the predicted profit, and whether the profit-only and combined-fairness policies would promote that customer.

The app reads two small files that the notebook's appendix exports: `app/policy_data.csv` (2.2 MB: predicted uplift, treatment, outcome, gender and age group per validation/holdout customer, with no IDs) and `app/uplift_model.json` (the Logistic Regression coefficients, checked to reproduce scikit-learn's predictions exactly).

```bash
pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py
```

![Score a customer panel: a 22-year-old man with 85 past purchase lines has +0.92 pp predicted uplift. Profit-only targeting skips him (below the 2 pp break-even), while combined-fairness targeting promotes him because he is in the top 69% of his age × gender group.](docs/images/score_customer.png)

*Example: profit-only targeting skips this 22-year-old customer (predicted uplift +0.92 pp is below the 2 pp break-even), but the combined-fairness policy promotes him because he ranks in the top 69% of his own age × gender group. The app also warns that the model under-predicts uplift for under-25s.*

## Repository

```text
app/streamlit_app.py                     interactive demo (reads app/policy_data.csv)
notebooks/causal_marketing_final.ipynb   clean end-to-end analysis
executive_summary.md                     one-page summary
requirements.txt
data/raw/                                RetailHero CSVs (not committed)
data/processed/                          generated feature cache (not committed)
```
