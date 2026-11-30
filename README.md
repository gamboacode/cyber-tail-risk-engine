# Cyber Tail Risk Engine

A quantitative cyber risk modeling engine in Python that combines **self-exciting arrival processes (Hawkes MLE)**, **extreme value tail modeling (Pareto & Generalized Pareto Distribution)**, **network contagion & stress testing**, and **SQLite feature engineering** to quantify annual cyber loss distributions, Value at Risk (VaR), and Expected Shortfall (ES).

## Architecture & Modules

```text
cyber-tail-risk-engine/
├── data/
│   └── cyber_risk.sqlite                  # Relational store (PRAGMA foreign_keys = ON)
├── scripts/
│   └── seed_data.py                       # Idempotent seeding (CISA KEV + synthetic incidents/graph)
├── sql/
│   └── feature_extraction.sql             # Inter-arrival deltas, tier metrics, 3-hop blast radius
├── src/cyber_tail_risk_engine/
│   ├── db.py                              # Schema initialization & SQLite helpers
│   ├── hawkes.py                          # O(N) exponential Hawkes log-likelihood, MLE & rescaling
│   ├── severity.py                        # Pareto/GPD fitting, compound simulation, VaR & ES
│   ├── contagion.py                       # Intrinsic/coupled asset risk, blast radius & stress scenarios
│   └── pipeline.py                        # End-to-end orchestration, JSON export & CLI entry point
└── tests/
    ├── test_db.py
    ├── test_hawkes.py
    ├── test_severity.py
    ├── test_contagion.py
    └── test_pipeline.py
```

## Mathematical & Modeling Overview

### 1. Exponential Hawkes Arrival Process (`hawkes.py`)
Models clustered incident arrivals with baseline rate $\mu > 0$, excitation $\alpha \ge 0$, and decay $\beta > 0$ under stationarity $\eta = \alpha / \beta < 1$.

* **Recursive excitation filter ($O(N)$):**
  $$R_i = e^{-\beta \Delta t_i}(1 + R_{i-1}), \quad \Delta t_i = t_i - t_{i-1}$$
* **Log-likelihood & compensator:** Evaluates exact log-likelihood over observation horizon $T$ in linear time and computes time-rescaled intervals $\tau_i = \Lambda(t_i) - \Lambda(t_{i-1})$ for goodness-of-fit diagnostics.
* **Parameter estimation:** Fits $(\mu, \alpha, \beta)$ via `scipy.optimize.minimize` with stationarity and positivity constraints.

### 2. Tail Severity & Risk Metrics (`severity.py`)
Models total incident financial loss (`direct_loss_usd + business_interruption_usd + regulatory_fine_usd`).

* **Pareto & Threshold GPD MLE:** Fits Pareto tail parameters and Generalized Pareto Distribution (GPD) exceedances above a high quantile/value threshold using profile-seeded optimization.
* **Compound Annual Loss Simulation:** Simulates arrival counts and severity draws across Monte Carlo paths (`n_paths`) with fixed random seeds for reproducibility.
* **Risk Measures:** Computes empirical **Value at Risk ($\text{VaR}_q$)** and **Expected Shortfall ($\text{ES}_q$)** (conditional tail expectation above $\text{VaR}_q$), ensuring $\text{ES}_q \ge \text{VaR}_q$.

### 3. Asset Contagion & Stress Scenarios (`contagion.py`)
* **Network Propagation:** Combines intrinsic asset exposure with cycle-free 3-hop downstream blast radius from `sql/feature_extraction.sql` to compute coupled asset risk scores.
* **Stress Scenarios:** Evaluates `baseline`, `elevated_arrivals`, `severe_tail`, and `compound_storm` across simulated loss paths.

## Environment & Windows Compatibility Notes

* **Python & Virtual Environment:** Built on signed official **Python 3.12** with a local `.venv` virtual environment.
* **SQLite Choice:** Uses built-in `sqlite3` (`data/cyber_risk.sqlite`) with foreign keys explicitly enabled (`PRAGMA foreign_keys = ON;`), avoiding native binary/trampoline blocks under strict Windows Application Control / Smart App Control policies.

## Running Tests & Pipeline

Run the test suite from the repository root:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

Run the end-to-end pipeline and export a summary JSON report (`reports/` is git-ignored):

```powershell
.venv\Scripts\python.exe -m cyber_tail_risk_engine.pipeline --out-json reports\risk_summary.json
```

## Performance Highlights

Evaluating the exponential Hawkes log-likelihood via the recursive $R_i$ state reduces per-evaluation cost from $O(N^2)$ pairwise loops to $O(N)$ linear passes while matching naive evaluation to floating-point machine precision (~$10^{-16}$ relative difference).