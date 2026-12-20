# Executive Summary: Causal Marketing & Fairness-Aware Targeting

**The problem.** A retailer pays for every promotion it sends, but many customers would have bought anyway. The goal was to find the customers whose purchases the promotion actually *causes*, to estimate what that targeting is worth, and to check whether it treats gender and age groups very differently.

**The data.** X5 RetailHero: a randomized promotional experiment with 200,039 customers, plus 45.8 million historical purchase lines (4.4 GB). Because the promotion was randomly assigned (50/50 split, balanced on every pre-campaign variable), treated-vs-control differences can be read as causal effects.

**The approach.**
1. Measured the average effect of the promotion with a two-proportion test and confidence intervals.
2. Built 22 pre-campaign customer features with DuckDB. This fixed a spending double-count and excluded a field that contained post-campaign information.
3. Trained uplift models (Logistic Regression and Gradient Boosting T-Learners, plus an X-Learner) and compared them by **observed uplift among the customers they target**, not by accuracy. The comparison was confirmed with 5-fold cross-validation.
4. Converted predicted uplift into a profit rule under illustrative economics (₹500 margin per extra purchase, ₹10 per promotion).
5. Measured selection-rate gaps by gender and age, and the profit cost of closing them.
6. Evaluated the final policies once, on 40,008 customers never used for any decision.

**Results.**

| Result | Value |
|---|---|
| Average promotion effect | **+3.3 pp** purchase rate (highly significant) |
| Uplift-targeted customers (holdout) | **+4.2 to +4.5 pp**, about **+1 pp better than random targeting** (statistically significant) |
| Model comparison | In 5-fold cross-validation, the simple 5-feature model ranked customers **better** than the more accurate 22-feature model (+1.4 pp uplift in the top 20%). An uplift-specific X-Learner did not beat it either. Qini curves, which check every targeting cut-off, gave the same order. |
| Fairness | The profit-only policy selected 78% of women vs 58% of men, and 22% of under-25s vs 91% of over-60s. A combined age–gender constraint closed both gaps to ≈0 while keeping 91% of model-predicted profit. |
| Fair vs profit-only on the holdout | No detectable difference in observed uplift (+0.28 pp, CI −0.32 to +0.85) |

**What this means.** Uplift targeting delivers a real but modest improvement over promoting at random. In this dataset, enforcing demographic parity showed no measurable loss in observed effectiveness. The model also under-predicted the response of young customers, which suggests part of the original age disparity came from the model rather than from real differences in customer behaviour.

**Limitations.** All ₹ figures rest on assumed economics and are estimates, not realized profit. The campaign date is taken from the dataset documentation. There is one final holdout, although model comparisons were confirmed with cross-validation. Demographic parity is one fairness definition among several. A prospective A/B test of the chosen policy against random targeting is the right next step before any rollout.
