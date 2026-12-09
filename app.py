from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from cyber_tail_risk_engine.copula_sim import CopulaSimConfig, run_copula_simulation
from cyber_tail_risk_engine.optimizer import SecurityControlParams, optimize_security_budget
from cyber_tail_risk_engine.pipeline import run_risk_pipeline

from cyber_tail_risk_engine.optimizer import (
    SecurityControlParams,
    optimize_security_budget,
    trace_efficient_frontier,
)

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "reports" / "risk_summary.json"
FIGURES_DIR = ROOT / "reports" / "figures"

DEFAULT_CORR = np.array(
    [
        [1.00, 0.70, 0.45],
        [0.70, 1.00, 0.55],
        [0.45, 0.55, 1.00],
    ],
    dtype=np.float64,
)

st.set_page_config(
    page_title="Cyber Tail-Risk & Budget Engine",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_saved_summary(path_str: str) -> dict:
    p = Path(path_str)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def cached_pipeline(n_paths: int, seed: int, copula_df: float) -> dict:
    summary = run_risk_pipeline(n_paths=n_paths, seed=seed, copula_df=copula_df)
    return json.loads(json.dumps(summary, default=lambda o: o.__dict__))


@st.cache_data(show_spinner=False)
def cached_budget_and_sim(
    budget_dollars: float,
    base_rates: tuple[float, float, float],
    pareto_alpha: float,
    pareto_scale: float,
    copula_df: float,
    n_paths: int,
    seed: int,
    hawkes_baseline: tuple[float, float, float],
    use_gaussian: bool,
) -> dict:
    alloc = optimize_security_budget(
        budget=budget_dollars,
        base_correlation_matrix=DEFAULT_CORR,
        hawkes_baseline=hawkes_baseline,
    )
    scaled_rates = tuple(r * alloc.effective_rate_multiplier for r in base_rates)
    cfg = CopulaSimConfig(
        tier_annual_rates=(scaled_rates[0], scaled_rates[1], scaled_rates[2]),
        pareto_alpha=pareto_alpha,
        pareto_scale=pareto_scale,
        correlation_matrix=alloc.segmented_correlation_matrix,
        df=copula_df,
        n_paths=n_paths,
        seed=seed,
    )
    sim = run_copula_simulation(cfg, use_gaussian_benchmark=use_gaussian)

    base_cfg = CopulaSimConfig(
        tier_annual_rates=base_rates,
        pareto_alpha=pareto_alpha,
        pareto_scale=pareto_scale,
        correlation_matrix=DEFAULT_CORR,
        df=copula_df,
        n_paths=n_paths,
        seed=seed,
    )
    base_sim = run_copula_simulation(base_cfg, use_gaussian_benchmark=use_gaussian)

    return {
        "alloc": {
            "budget": alloc.budget,
            "total_spend": alloc.total_spend,
            "effort_perimeter": alloc.effort_perimeter,
            "effort_patching": alloc.effort_patching,
            "effort_segmentation": alloc.effort_segmentation,
            "spend_perimeter": alloc.spend_perimeter,
            "spend_patching": alloc.spend_patching,
            "spend_segmentation": alloc.spend_segmentation,
            "effective_rate_multiplier": alloc.effective_rate_multiplier,
            "solver_status": alloc.solver_status,
        },
        "sim": {
            "mean_total_loss": sim.mean_total_loss,
            "var_95": sim.var_95,
            "es_95": sim.es_95,
            "var_99": sim.var_99,
            "es_99": sim.es_99,
            "var_999": sim.var_999,
            "upper_tail_dependence_12": sim.upper_tail_dependence_12,
            "tier_mean_losses": sim.tier_mean_losses,
        },
        "baseline_sim": {
            "mean_total_loss": base_sim.mean_total_loss,
            "var_95": base_sim.var_95,
            "es_95": base_sim.es_95,
            "var_99": base_sim.var_99,
            "es_99": base_sim.es_99,
            "var_999": base_sim.var_999,
            "upper_tail_dependence_12": base_sim.upper_tail_dependence_12,
            "tier_mean_losses": base_sim.tier_mean_losses,
        },
        "total_losses": sim.total_losses.tolist(),
    }

@st.cache_data(show_spinner=False)
def make_exceedance_figure(
    losses_list: list[float],
    var_99: float,
    es_99: float,
    title: str,
):
    losses = np.asarray(losses_list, dtype=np.float64)
    sorted_losses = np.sort(losses)
    n = max(sorted_losses.size, 1)
    exceed_prob = np.arange(n, 0, -1, dtype=np.float64) / n

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(sorted_losses, exceed_prob, linewidth=1.8, label="Annual Loss Exceedance")
    ax.axvline(var_99, linestyle="--", linewidth=1.2, label=f"99% VaR (${var_99:,.0f})")
    ax.axvline(es_99, linestyle=":", linewidth=1.4, label=f"99% ES (${es_99:,.0f})")
    ax.set_yscale("log")
    ax.set_xlabel("Annual Cyber Loss ($)")
    ax.set_ylabel("Exceedance Probability P(L > x)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False)
def make_allocation_figure(alloc_d: dict):
    levers = ["Perimeter\n(Arrival μ)", "Patching\n(Decay β)", "Segmentation\n(Corr R)"]
    spends = [
        float(alloc_d["spend_perimeter"]),
        float(alloc_d["spend_patching"]),
        float(alloc_d["spend_segmentation"]),
    ]
    efforts = [
        float(alloc_d["effort_perimeter"]) * 100.0,
        float(alloc_d["effort_patching"]) * 100.0,
        float(alloc_d["effort_segmentation"]) * 100.0,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.6))

    ax1.bar(levers, spends)
    ax1.set_title("Optimal Spend ($)")
    ax1.set_ylabel("Spend ($)")
    ax1.tick_params(axis="x", labelsize=8)
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(levers, efforts)
    ax2.set_title("Control Effort (%)")
    ax2.set_ylabel("Effort (%)")
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="x", labelsize=8)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False)
def make_comparison_figure(base_sim_d: dict, post_sim_d: dict):
    labels = ["Mean", "95% VaR", "99% VaR", "99% ES", "99.9% VaR"]
    keys = ["mean_total_loss", "var_95", "var_99", "es_99", "var_999"]

    base_vals = [float(base_sim_d[k]) for k in keys]
    post_vals = [float(post_sim_d[k]) for k in keys]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(x - width / 2, base_vals, width, label="Baseline ($0 Budget)")
    ax.bar(x + width / 2, post_vals, width, label="Post-Spend")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Loss ($)")
    ax.set_title("Baseline vs. Post-Spend Risk Profile")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


st.title("Quantitative Cyber Tail-Risk & Security Budget Engine")
st.caption(
    "Synthetic-data notice: Default results use synthetic data generated via `scripts/seed_data.py` "
    "for local reproducibility and stress testing. The SQLite schema supports real incident/loss tables."
)

@st.cache_data(show_spinner=False)
def cached_frontier(
    budgets_tuple: tuple[float, ...],
    base_rates: tuple[float, float, float],
    pareto_alpha: float,
    pareto_scale: float,
    copula_df: float,
    n_paths: int,
    seed: int,
    hawkes_baseline: tuple[float, float, float],
    use_gaussian: bool,
) -> list[dict]:
    base_cfg = CopulaSimConfig(
        tier_annual_rates=base_rates,
        pareto_alpha=pareto_alpha,
        pareto_scale=pareto_scale,
        correlation_matrix=DEFAULT_CORR,
        df=copula_df,
        n_paths=n_paths,
        seed=seed,
    )
    if use_gaussian:
        rows: list[dict] = []
        for b in budgets_tuple:
            alloc = optimize_security_budget(
                budget=float(b),
                base_correlation_matrix=DEFAULT_CORR,
                hawkes_baseline=hawkes_baseline,
            )
            scaled = tuple(r * alloc.effective_rate_multiplier for r in base_rates)
            sim = run_copula_simulation(
                CopulaSimConfig(
                    tier_annual_rates=(scaled[0], scaled[1], scaled[2]),
                    pareto_alpha=pareto_alpha,
                    pareto_scale=pareto_scale,
                    correlation_matrix=alloc.segmented_correlation_matrix,
                    df=copula_df,
                    n_paths=n_paths,
                    seed=seed,
                ),
                use_gaussian_benchmark=True,
            )
            rows.append(
                {
                    "budget": float(b),
                    "es_99": float(sim.es_99),
                    "var_99": float(sim.var_99),
                }
            )
        return rows

    pairs = trace_efficient_frontier(
        list(budgets_tuple),
        base_cfg,
        hawkes_baseline=hawkes_baseline,
    )
    return [
        {
            "budget": float(alloc.budget),
            "es_99": float(sim.es_99),
            "var_99": float(sim.var_99),
        }
        for alloc, sim in pairs
    ]


def build_frontier_figure(
    frontier_rows: list[dict],
    active_budget: float,
    active_es_99: float,
):
    budgets_k = [r["budget"] / 1_000.0 for r in frontier_rows]
    es_m = [r["es_99"] / 1_000_000.0 for r in frontier_rows]

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(budgets_k, es_m, marker="o", linewidth=1.8, label="Efficient Frontier (99% ES)")
    ax.scatter(
        [active_budget / 1_000.0],
        [active_es_99 / 1_000_000.0],
        s=95,
        zorder=5,
        label=f"Current Budget (${active_budget:,.0f})",
    )
    ax.set_xlabel("Security Budget ($K)")
    ax.set_ylabel("99% Expected Shortfall ($M)")
    ax.set_title("Live Security Budget Efficient Frontier")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def build_arrival_rate_figure(
    base_annual_rate: float,
    rate_multiplier: float,
    effort_perimeter: float,
    effort_patching: float,
):
    post_annual_rate = base_annual_rate * rate_multiplier
    labels = ["Baseline Rate", "Post-Spend Rate"]
    values = [base_annual_rate, post_annual_rate]

    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ax.bar(labels, values, width=0.45)
    ax.set_ylabel("Expected Annual Incidents")
    ax.set_title(
        f"Arrival Rate Impact (Mult: {rate_multiplier:.2f}x | "
        f"Perimeter: {effort_perimeter:.0%}, Patching: {effort_patching:.0%})"
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig

def build_exceedance_figure(
    total_losses,
    var_99: float,
    es_99: float,
    title: str = "Annual Cyber Loss Exceedance Curve",
):
    losses = np.sort(np.asarray(total_losses, dtype=float))
    n = len(losses)
    exceed_prob = np.arange(n, 0, -1, dtype=float) / max(n, 1)

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.loglog(losses, exceed_prob, linewidth=1.8, label="Simulated Exceedance")
    ax.axvline(var_99, linestyle="--", linewidth=1.2, label=f"99% VaR (${var_99:,.0f})")
    ax.axvline(es_99, linestyle=":", linewidth=1.4, label=f"99% ES (${es_99:,.0f})")
    ax.set_xlabel("Annual Aggregate Loss ($)")
    ax.set_ylabel("Exceedance Probability P(L > x)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig

saved = load_saved_summary(str(SUMMARY_PATH))

with st.sidebar:
    st.header("Scenario & Budget Controls")
    budget_dollars = st.slider(
        "Security Budget ($)",
        min_value=0,
        max_value=1_500_000,
        value=600_000,
        step=50_000,
        help=(
            "Total spend cap passed to the cvxpy optimizer across perimeter "
            "(lowers baseline arrival rate), patching (increases decay rate), "
            "and segmentation (reduces cross-tier correlation)."
        ),
    )
    copula_df = st.slider(
        "Student-t Copula df",
        min_value=2.5,
        max_value=12.0,
        value=float(saved.get("copula_summary", {}).get("df", 3.5)),
        step=0.5,
        help=(
            "Degrees of freedom (> 2) for the Student-t copula. Lower values "
            "increase joint tail dependence across tiers during extreme events; "
            "higher values approach normal/Gaussian tail behavior."
        ),
    )
    sim_paths = st.select_slider(
        "Interactive Monte Carlo Paths",
        options=[1_000, 2_000, 5_000, 10_000],
        value=2_000,
        help="Number of simulated annual paths. Higher counts reduce tail Monte Carlo noise; lower counts update faster.",
    )
    seed = st.number_input(
        "Random Seed",
        min_value=1,
        max_value=999_999,
        value=42,
        step=1,
        help="Fixes the random number generator so slider tweaks compare scenarios on the same simulated draws.",
    )
    use_gaussian = st.checkbox(
        "Use Gaussian Copula Benchmark (zero tail dependence)",
        value=False,
        help="Replaces the Student-t copula with a Gaussian copula to show the impact of zero asymptotic upper-tail dependence.",
    )

    with st.expander("Control Guide"):
        st.markdown(
            "- **Budget ($):** Allocates optimal spend across perimeter, patching, and segmentation.\n"
            "- **Copula `df`:** Lower = stronger joint tail spikes; higher = lighter joint tail.\n"
            "- **Paths & Seed:** Control tail precision vs. speed, and apples-to-apples repeatability.\n"
            "- **Gaussian Benchmark:** Tests tail risk without Student-t joint tail dependence."
        )

# Derive baseline parameters from saved JSON when available, with sensible fallbacks
hawkes_mu = float(saved.get("hawkes_mu", 0.5))
hawkes_alpha = float(saved.get("hawkes_alpha", 0.8))
hawkes_beta = float(saved.get("hawkes_beta", 1.2))
pareto_alpha = float(saved.get("pareto_alpha", 2.2))
pareto_scale = float(saved.get("pareto_scale", 250_000.0))

n_inc = float(saved.get("n_incidents", 120))
hor_yrs = max(float(saved.get("horizon_years", 3.0)), 1e-6)
annual_rate = n_inc / hor_yrs
base_tier_rates = (annual_rate * 0.10, annual_rate * 0.30, annual_rate * 0.60)

result = cached_budget_and_sim(
    budget_dollars=float(budget_dollars),
    base_rates=base_tier_rates,
    pareto_alpha=pareto_alpha,
    pareto_scale=pareto_scale,
    copula_df=float(copula_df),
    n_paths=int(sim_paths),
    seed=int(seed),
    hawkes_baseline=(hawkes_mu, hawkes_alpha, hawkes_beta),
    use_gaussian=bool(use_gaussian),
)

alloc_d = result["alloc"]
sim_d = result["sim"]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Post-Spend Mean Loss", f"${sim_d['mean_total_loss']:,.0f}")
k2.metric("Post-Spend 99% VaR", f"${sim_d['var_99']:,.0f}")
k3.metric("Post-Spend 99% ES (CVaR)", f"${sim_d['es_99']:,.0f}")
k4.metric("Arrival Rate Multiplier", f"{alloc_d['effective_rate_multiplier']:.2f}x")

tab_overview, tab_opt, tab_diag = st.tabs(
    ["Report Charts & Overview", "Budget Allocation & Tail Risk", "Pipeline Diagnostics"]
)

with tab_overview:
    if saved:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Incidents (Horizon)",
            f"{saved.get('n_incidents', 0)} ({saved.get('horizon_years', 0):.1f}y)",
        )
        c2.metric("Hawkes Branching Ratio", f"{saved.get('hawkes_branching_ratio', 0):.3f}")
        c3.metric("Saved Baseline 99% VaR", f"${saved.get('baseline_var_99', 0):,.0f}")
        c4.metric("Saved Baseline 99% ES", f"${saved.get('baseline_es_99', 0):,.0f}")

    st.subheader("Live Risk & Budget Views")
    col_left, col_right = st.columns(2)

    with col_left:
        fig_ep_main = build_exceedance_figure(
            result["total_losses"],
            sim_d["var_99"],
            sim_d["es_99"],
            title=f"Live Exceedance (Budget=${budget_dollars:,.0f}, df={copula_df:.1f})",
        )
        st.pyplot(fig_ep_main, use_container_width=True)
        plt.close(fig_ep_main)

    with col_right:
        frontier_rows = cached_frontier(
            budgets_tuple=(0.0, 250_000.0, 500_000.0, 750_000.0, 1_000_000.0, 1_250_000.0),
            base_rates=base_tier_rates,
            pareto_alpha=pareto_alpha,
            pareto_scale=pareto_scale,
            copula_df=float(copula_df),
            n_paths=int(sim_paths),
            seed=int(seed),
            hawkes_baseline=(hawkes_mu, hawkes_alpha, hawkes_beta),
            use_gaussian=bool(use_gaussian),
        )
        fig_frontier = build_frontier_figure(
            frontier_rows,
            active_budget=float(budget_dollars),
            active_es_99=float(sim_d["es_99"]),
        )
        st.pyplot(fig_frontier, use_container_width=True)
        plt.close(fig_frontier)

    fig_rate = build_arrival_rate_figure(
        base_annual_rate=annual_rate,
        rate_multiplier=float(alloc_d["effective_rate_multiplier"]),
        effort_perimeter=float(alloc_d["effort_perimeter"]),
        effort_patching=float(alloc_d["effort_patching"]),
    )
    st.pyplot(fig_rate, use_container_width=True)
    plt.close(fig_rate)

    with st.expander("Static Baseline Report Figures (`reports/figures/`)"):
        for fname, caption in [
            ("loss_exceedance_curve.png", "Saved Annual Cyber Loss Exceedance Curve"),
            ("hawkes_intensity.png", "Saved Hawkes Conditional Arrival Intensity"),
            ("security_budget_frontier.png", "Saved Security Budget Efficient Frontier"),
        ]:
            img_path = FIGURES_DIR / fname
            if img_path.exists():
                st.image(str(img_path), caption=caption, use_container_width=True)

with tab_opt:
    
    st.subheader("Convex Allocation (`optimize_security_budget`)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Perimeter Effort / Spend", f"{alloc_d['effort_perimeter']:.1%}", f"${alloc_d['spend_perimeter']:,.0f}")
    m2.metric("Patching Effort / Spend", f"{alloc_d['effort_patching']:.1%}", f"${alloc_d['spend_patching']:,.0f}")
    m3.metric("Segmentation Effort / Spend", f"{alloc_d['effort_segmentation']:.1%}", f"${alloc_d['spend_segmentation']:,.0f}")

    with st.expander("Control Definitions & Tail-Risk Mechanics", expanded=False):
        col_p, col_pat, col_seg = st.columns(3)
        with col_p:
            st.markdown("**Perimeter Controls**")
            st.caption(
                "Firewalls, WAFs, email gateways, and edge access defenses. "
                "These controls reduce initial incident arrival frequency, subject to diminishing returns at higher spend."
            )
        with col_pat:
            st.markdown("**Patching & Vulnerability Mgmt**")
            st.caption(
                "Timely remediation of known flaws and exposed services. "
                "These controls lower exploit success rates and curtail rapid wave-style spread across hosts."
            )
        with col_seg:
            st.markdown("**Network Segmentation**")
            st.caption(
                "Zero-trust boundaries, VLANs/VPCs, and least-privilege east-west controls. "
                "These controls limit lateral movement and reduce cross-tier tail correlation (99% VaR / ES)."
            )

    st.write(
        f"**Solver status:** `{alloc_d['solver_status']}` | "
        f"**99.9% VaR:** `${sim_d['var_999']:,.0f}` | "
        f"**Tier 1–2 Upper Tail Dependence (λ_U):** `{sim_d['upper_tail_dependence_12']:.3f}`"
    )
    if saved.get("efficient_frontier"):
        st.subheader("Saved Efficient Frontier Table")
        st.dataframe(saved["efficient_frontier"], use_container_width=True)

    fig_ep = make_exceedance_figure(
    result["total_losses"],
    sim_d["var_99"],
    sim_d["es_99"],
    title=f"Loss Exceedance (Budget=${budget_dollars:,.0f}, df={copula_df:.1f})",
    )
    st.pyplot(fig_ep, use_container_width=True)
    plt.close(fig_ep)

    fig_alloc = make_allocation_figure(alloc_d)
    st.pyplot(fig_alloc, use_container_width=True)
    plt.close(fig_alloc)

    fig_comp = make_comparison_figure(result["baseline_sim"], sim_d)
    st.pyplot(fig_comp, use_container_width=True)
    plt.close(fig_comp)

with tab_diag:
    if saved.get("stress_scenarios"):
        st.subheader("Stress Scenarios")
        st.dataframe(saved["stress_scenarios"], use_container_width=True)
    if saved.get("gpd_threshold_sweep"):
        st.subheader("GPD Threshold Sweep")
        st.dataframe(saved["gpd_threshold_sweep"], use_container_width=True)
    if saved:
        with st.expander("Full `risk_summary.json` Payload"):
            st.json(saved)