# Cyber Tail-Risk Engine

A quantitative modeling engine that estimates the financial risk of rare, severe cyber incidents and determines how to allocate a security budget to reduce those worst-case losses.

---

## 1. What Problem Does This Solve?

Most cyber risk reports focus on **average** incident costs. In reality, cyber losses are driven by rare, extreme events—such as ransomware outbreaks or cascading breaches—that happen in clusters and spread across connected systems.

This project answers three practical questions:
1. **How often do attacks arrive, and do they cluster?** (Arrival modeling)
2. **How bad can a single worst-case year get?** (Tail loss modeling)
3. **Where should we spend a fixed security budget to cut worst-case risk the most?** (Budget optimization)

---

## Interactive Dashboard (`app.py`)

Explore how security spend, arrival clustering, and tail dependence reshape annual cyber loss distributions using the interactive Streamlit app:

- **Live Demo:** [https://cyber-tail-risk-engine-gamboa.streamlit.app/](https://cyber-tail-risk-engine-gamboa.streamlit.app/)

### What You Can Explore
- **Overview & Live Risk Views:** Dynamic loss exceedance curve with 99% VaR / Expected Shortfall markers, live security budget efficient frontier with a marker for your selected budget, and post-spend arrival rate impact. Also includes saved baseline summary metrics and optional access to static reports/figures/*.png artifacts.
- **Budget Allocation & Tail Risk:** Convex security budget optimization across **Perimeter**, **Patching**, and **Segmentation**, with live charts for budget allocation, control effort, and baseline vs. post-spend risk comparison, plus control definitions and tail-risk mechanics.
- **Pipeline Diagnostics:** Stress scenarios, GPD threshold sweep data, and the saved `reports/risk_summary.json` payload.

### Interactive Controls
- **Security Budget ($):** Adjusts total spend across perimeter, patching, and segmentation controls.
- **Student-$t$ Copula `df`:** Tunes tail heaviness and joint extreme dependence.
- **Interactive Monte Carlo Paths & Random Seed:** Balances simulation speed vs. precision and controls reproducibility.
- **Gaussian Copula Benchmark:** Compares heavy-tailed Student-$t$ simulation against a zero-tail-dependence Gaussian benchmark.

### Run Locally
```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 2. How the Model Works

Instead of assuming attacks happen independently at a steady pace with bell-curve costs, the engine combines five building blocks:

### A. Asset & Network Data Layer (`sql/`, `db.py`)
- Stores 500 enterprise assets across three criticality tiers (**Tier 1**: Crown-jewel databases/core systems, **Tier 2**: Internal applications, **Tier 3**: Edge/perimeter services), along with known vulnerabilities, network connections, and historical incident losses in **SQLite**.
- Uses SQL queries (including a cycle-safe recursive graph traversal) to measure how many downstream systems an attacker can reach within 3 network hops ("blast radius") and how fast vulnerabilities get patched.

### B. Incident Clustering (`hawkes.py`)
- **Standard assumption:** Attacks arrive randomly at a constant rate (a Poisson process).
- **Our approach:** Uses a **Hawkes self-exciting process**. When an incident happens, the short-term probability of follow-on attacks spikes and then decays exponentially as teams contain and patch the issue.
- **Key parameters:**
  - $\mu$: Baseline background arrival rate (events/year).
  - $\alpha$: How much each incident raises the risk of immediate follow-on attacks.
  - $\beta$: How fast that elevated risk decays back toward normal.
  - $\alpha / \beta$: Branching ratio. This parameter must stay below `1.0` so attack cascades eventually die out rather than exploding infinitely.

### C. Extreme Loss Severity (`severity.py`)
- Uses **Extreme Value Theory (EVT)**—fitting **Pareto** and **Generalized Pareto (GPD)** distributions to historical losses—to model heavy tails where a small percentage of incidents accounts for most financial damage.
- Summarizes risk using two standard industry metrics:
  - **$\text{VaR}_{99\%}$ (Value at Risk):** The annual loss threshold you will stay under 99% of the time (1-in-100-year threshold).
  - **$\text{ES}_{99\%}$ (Expected Shortfall):** The *average* annual loss in that worst 1% of years, capturing how severe losses become once the 99% threshold is breached.

### D. Cross-Tier Contagion and Tail Dependence (`contagion.py`, `copula_sim.py`)
- Ranks assets by combining their financial value, unpatched vulnerabilities, and 3-hop network blast radius.
- Simulates 25,000+ multi-tier years using a **Student-$t$ copula**. Unlike a Gaussian (normal) copula—which underestimates the chance of multiple systems failing together—a Student-$t$ copula captures **tail dependence**, meaning extreme shocks across Tier 1, Tier 2, and Tier 3 systems are much more likely to happen in the same bad year.

### E. Security Budget Optimization (`optimizer.py`)
- Uses convex optimization (`cvxpy`) to split a fixed security budget across three normalized control levers (each scaled from `0.0` = no effort to `1.0` = maximum modeled effort):
  1. **Perimeter ($x_\mu$):** Hardens external entry points (e.g., MFA, WAF, email filtering) to lower the baseline attack rate $\mu$.
  2. **Patching ($x_\beta$):** Accelerates vulnerability remediation and containment so attack clusters decay faster (higher $\beta$).
  3. **Segmentation ($s$):** Restricts lateral movement between tiers (e.g., VLAN/firewall isolation), lowering cross-tier correlation so a breach in one zone does not cascade into others.

---

## 3. Data Sources & Model Validation

- **Why Synthetic Data Is Used:** Enterprise breach histories are typically confidential and contain very few extreme tail observations. A seeded synthetic generator (`scripts/seed_data.py`) builds a reproducible 500-asset topology, vulnerability table, network graph, and incident stream in SQLite so the full pipeline can be tested and stress-tested deterministically.
- **How We Guard Against "Fake" Results:** Rather than tuning parameters by hand for a single chart, the project checks estimators against known synthetic ground truth, runs Kolmogorov–Smirnov and AIC diagnostics on arrival clustering, checks GPD threshold stability on heavy tails, tests stress regimes (`baseline`, `elevated_arrivals`, `severe_tail`, `compound_storm`), and enforces invariants with `pytest`.
- **Using Real Data:** The SQLite schema (`sql/schema.sql`) and feature queries (`sql/feature_extraction.sql`) separate data ingestion from modeling. Swapping in real incident timestamps, loss amounts, asset tiers, or network edges only requires populating those same tables.

---

## 4. Key Results & Visual Outputs

Running the end-to-end pipeline (`pipeline.py`) and report generator (`scripts/plot_risk_report.py`) produces three core views:

### 1. Attack Clustering Over Time
![Hawkes Conditional Intensity](reports/figures/hawkes_intensity.png)
- **What it shows:** The estimated attack rate $\lambda(t)$ over a 1-year window alongside observed incident timestamps (red ticks). Clusters of arrivals push intensity well above the baseline rate $\mu$, while quieter periods allow it to decay.

### 2. Annual Loss Exceedance Curve
![Annual Cyber Loss Exceedance Curve](reports/figures/loss_exceedance_curve.png)
- **What it shows:** On a log-log scale, the probability $P(L > x)$ that total annual loss $L$ exceeds any dollar threshold $x$.
- **Headline baseline numbers:** Mean next-year loss of **\$21.60M**, **$\text{VaR}_{99\%}$ of \$25.91M**, and **$\text{ES}_{99\%}$ of \$26.59M**. Annual incident counts are drawn from the fitted Hawkes process, starting from the excitation state at the end of the data. A constant-rate Poisson benchmark at the recent incident rate gives \$20.25M, \$23.39M and \$24.15M. The jagged right tail reflects rare, extreme simulation years.

### 3. Security Budget Efficient Frontier
![Security Budget Frontier](reports/figures/security_budget_frontier.png)
- **What it shows:** How increasing the security budget reduces tail risk (left) and how the optimizer balances effort across perimeter defense, patching, and segmentation with diminishing marginal returns (right).
- **Headline impact:** Allocating **\$1.25M** across the three controls cuts **$\text{ES}_{99\%}$ from \$26.65M down to \$9.17M** (and brings $\text{VaR}_{99.9\%}$ to **\$9.65M**).

---

## 5. Repository Structure

```text
├── app.py                        # Interactive Streamlit dashboard
├── sql/
│   ├── schema.sql                # Relational schema (assets, vulnerabilities, edges, incidents)
│   └── feature_extraction.sql    # Inter-arrival times, MTTR by tier, 3-hop blast radius CTE
├── src/cyber_tail_risk_engine/
│   ├── db.py                     # SQLite connection and foreign-key enforcement
│   ├── hawkes.py                 # O(N) Hawkes MLE, time-rescaling residuals, Kolmogorov-Smirnov and Akaike Information Criterion diagnostics
│   ├── severity.py               # Pareto/GPD tail fitting, threshold stability, VaR and ES
│   ├── contagion.py              # Graph blast-radius scoring and stress scenario runner
│   ├── copula_sim.py             # Vectorized Student-t vs. Gaussian copula Monte Carlo
│   ├── optimizer.py              # cvxpy budget allocation and efficient frontier solver
│   ├── backtest.py               # Walk-forward backtest: Kupiec, Christoffersen, PIT, ES ratio
│   └── pipeline.py               # End-to-end orchestration and JSON report export
├── scripts/
│   ├── seed_data.py              # Synthetic enterprise topology and incident generator
│   └── plot_risk_report.py       # Generates PNG charts from pipeline output
└── tests/                        # Unit and integration test suite (pytest)

## 6. Backtest (`backtest.py`, `scripts/run_backtest.py`)

A walk-forward backtest checks the forecasts out of sample. At each weekly origin the models are fitted on incidents before that date only, then used to simulate the next window's aggregate loss. All models share the same Pareto severity fit, so differences come from the arrival model alone:

- **Hawkes:** self-exciting arrivals fitted on all earlier incidents, simulated forward from the excitation state at the origin.
- **Poisson (all history):** constant rate estimated on all earlier incidents.
- **Poisson (rolling 1y):** constant rate estimated on the most recent year.

Tests: Kupiec coverage, Christoffersen independence and conditional coverage, PIT uniformity (KS), ES ratio and pinball loss. Run with `uv run python scripts/run_backtest.py`; output goes to `reports/backtest_summary.json` and `reports/figures/backtest.png`.

**Result on the synthetic incident stream (155 weekly windows after 2 years of warm-up):**

| Arrival model | 95% exceedances (expected 7.8) | Kupiec p | 99% exceedances (expected 1.6) | PIT KS p | Pinball loss, 95% |
|---|---|---|---|---|---|
| Hawkes | 6 | 0.50 | 3 | 0.56 | 22,403 |
| Poisson, all history | 28 | <0.001 | 4 | <0.001 | 27,804 |
| Poisson, rolling 1y | 11 | 0.26 | 2 | 0.38 | 22,258 |

With 4-week windows (38 windows): Hawkes passes (4 vs 1.9 exceedances at 95%, p = 0.17), Poisson on all history fails (10, p < 0.001) and the rolling Poisson is borderline (5, p = 0.053).

What this shows:
- **Clustering and trend are real in this data.** The incident rate rises from about 4 to about 9.5 per week over the first three years. A Poisson rate from all history lags that and under-states risk. Hawkes captures it and is also better on AIC (by 120 points).
- **Hawkes is the better-calibrated model, but a well-chosen rolling Poisson is competitive.** The rolling Poisson has similar pinball loss. The one-year window was chosen after looking at this data, so treat its pass as optimistic.
- **Hawkes needs a long history.** On a one-year window the likelihood is flat and the fitted branching ratio runs to its bound, so the pipeline fits Hawkes on the full history and uses the recent window only for constant-rate quantities (Poisson benchmark, stress scenarios, copula tiers).
- **Parameter recovery:** on the full history the fitted branching ratio is 0.69, against 0.67 used to generate the data.
- **Power is low at 99%:** about 1.6 expected exceedances in 155 windows.
- **The data are synthetic**, so this tests the engine, not a real portfolio.
