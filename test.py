from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math
import random
import statistics
import matplotlib.pyplot as plt
import seaborn as sns

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


@dataclass
class Params:
    # Time
    T: int = 180  # days

    # Workers
    n_workers: int = 20
    capacity_per_worker: float = 1.0  # normalized capacity units/day
    wage_per_worker: float = 120.0  # per day

    # Demand/customers
    initial_customers: int = 2000
    demand_per_customer: float = 0.02  # expected tickets per customer per day (Poisson mean factor)

    # Service/quality production function
    base_close_rate: float = 2.0   # expected closures per capacity unit at g=0
    alpha_speed: float = 1.2       # speed gain from gaming g
    p_defect0: float = 0.03        # baseline defect probability at g=0
    beta_defect: float = 0.18      # defect increase with gaming g

    # Rework
    rework_delay: int = 3          # days before defect returns as rework
    rework_counts_for_kpi: bool = False  # policy choice
    rework_cost: float = 40.0      # internal cost per defect (beyond labor)

    # Satisfaction & churn
    satisfaction0: float = 0.85
    sat_gain_per_good: float = 0.00004
    sat_loss_per_defect: float = 0.00030

    churn_min: float = 0.0001
    churn_max: float = 0.01
    churn_sensitivity: float = 8.0  # how strongly churn rises when satisfaction is low

    # Money
    revenue_per_good_ticket: float = 90.0

    # Incentives / policy levers
    bonus_per_closure: float = 8.0
    bonus_quality_weight: float = 0.0  # scenario lever: if >0, subtracts defects from bonus KPI
    defect_penalty: float = 0.0        # scenario lever: direct penalty per defect (audited or certain)

    # Worker behavior model
    g_grid: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    effort_cost_lambda: float = 2.0
    risk_aversion_mu: float = 15.0
    softmax_tau: float = 0.15  # lower = more greedy; higher = more random


@dataclass
class Worker:
    wid: int

    # You can extend with heterogeneity:
    # base_skill: float = 1.0
    # quality_proneness: float = 1.0
    def choose_gaming_level(self, rng: random.Random, params: Params, context: Dict) -> float:
        """
        Bounded-rational choice: evaluate expected utility on discrete grid → softmax selection.
        """
        p = params
        utilities = []

        total_capacity_today = p.n_workers * p.capacity_per_worker

        backlog_pressure = (context["backlog_new"] + context["backlog_rework"]) / max(1, total_capacity_today)

        for g in p.g_grid: # g_grid = (0.0, 0.25, 0.5, 0.75, 1.0)

            # 1. How many tickets this worker expects to close if they choose g
            close_rate_g = p.base_close_rate * (1.0 + p.alpha_speed * g)
            expected_closures_g = close_rate_g * p.capacity_per_worker * (1.0 + 0.3 * backlog_pressure)

            # 2. Money they expect from bonus
            bonus_g = p.bonus_per_closure * expected_closures_g

            # 3. Personal cost of effort (convex — gaming hard gets very tiring)
            effort_cost = p.effort_cost_lambda * g ** 1.5

            # 4. Defect-related downsides
            p_defect_g = clamp(p.p_defect0 + p.beta_defect * g, 0.0, 1.0)
            expected_defects_g = p_defect_g * expected_closures_g
            expected_penalty = p.defect_penalty * expected_defects_g + p.risk_aversion_mu * expected_defects_g

            long_term_risk = 0.05 * context["satisfaction"] * expected_defects_g
# final utility that the worker thinks he will get from g
            utility = bonus_g - effort_cost - expected_penalty - long_term_risk
            utilities.append(utility)
        # Softmax (Boltzmann) choice — probabilistic, not always max
        max_u = max(utilities) if utilities else 0
        if len(set(utilities)) == 1:   # degenerate case: all options equal
            probs = [1.0 / len(p.g_grid)] * len(p.g_grid)
        else:
            exp_u = [math.exp((u - max_u) / p.softmax_tau) for u in utilities]
            total = sum(exp_u)
            probs = [eu / total for eu in exp_u]
        # Sample one g according to the probabilities
        chosen_g = rng.choices(p.g_grid, weights=probs, k=1)[0]
        return chosen_g






@dataclass
class FirmState:
    day: int = 0
    customers_active: int = 0
    satisfaction: float = 0.0

    backlog_new: int = 0
    backlog_rework: int = 0

    # queue for delayed rework arrivals: list of counts by remaining delay
    rework_pipeline: List[int] = field(default_factory=list)


@dataclass
class DayMetrics:
    day: int
    arrivals_new: int
    arrivals_rework: int
    closed_new: int
    closed_rework: int
    defects: int
    backlog_new: int
    backlog_rework: int
    satisfaction: float
    customers_active: int
    bonus_paid: float
    revenue: float
    cost_wages: float
    cost_defects: float
    profit: float
    avg_g: float


class Simulation:
    def __init__(self, params: Params, seed: int):
        self.params = params
        self.rng = random.Random(seed)
        self.workers = [Worker(wid=i) for i in range(params.n_workers)]
        self.state = FirmState(
            day=0,
            customers_active=params.initial_customers,
            satisfaction=params.satisfaction0,
            backlog_new=0,
            backlog_rework=0,
            rework_pipeline=[0 for _ in range(params.rework_delay)]
        )
        self.metrics: List[DayMetrics] = []

    # ---------- stochastic helpers ----------
    def poisson(self, lam: float) -> int:
        """Knuth algorithm; OK for moderate lam. If lam is huge, you'd want a better method."""
        if lam <= 0:
            return 0
        L = math.exp(-lam)
        k = 0
        p = 1.0
        while p > L:
            k += 1
            p *= self.rng.random()
        return k - 1

    def binomial(self, n: int, p: float) -> int:
        # Simple direct method (fine for exam scale). Can be optimized if needed.
        p = clamp(p, 0.0, 1.0)
        x = 0
        for _ in range(n):
            if self.rng.random() < p:
                x += 1
        return x

    # ---------- model dynamics ----------
    def step(self) -> None:
        p = self.params
        s = self.state
        day = s.day

        # 1) Demand arrivals depend on active customers
        lam = p.demand_per_customer * s.customers_active
        arrivals_new = self.poisson(lam)
        s.backlog_new += arrivals_new

        # 2) Rework arrives from pipeline
        arrivals_rework = 0
        if p.rework_delay > 0:
            arrivals_rework = s.rework_pipeline.pop(0)
            s.rework_pipeline.append(0)
            s.backlog_rework += arrivals_rework

        # 3) Workers choose gaming level
        g_list: List[float] = []
        for w in self.workers:
            context = {
                "day": day,
                "backlog_new": s.backlog_new,
                "backlog_rework": s.backlog_rework,
                "satisfaction": s.satisfaction,
            }
            g = clamp(w.choose_gaming_level(self.rng, p, context), 0.0, 1.0)
            g_list.append(g)

        avg_g = statistics.mean(g_list) if g_list else 0.0
        # 4) Capacity allocation and ticket closing
        total_capacity = p.n_workers * p.capacity_per_worker

        close_rate = p.base_close_rate * (1.0 + p.alpha_speed * avg_g)
        p_defect = clamp(p.p_defect0 + p.beta_defect * avg_g, 0.0, 1.0)

        expected_throughput = close_rate * total_capacity
        realized_throughput = self.poisson(expected_throughput)

        can_process = min(realized_throughput, s.backlog_new + s.backlog_rework)

        # Serve rework first
        close_rework = min(s.backlog_rework, can_process)
        remaining = can_process - close_rework
        close_new = min(s.backlog_new, remaining)

        s.backlog_rework -= close_rework
        s.backlog_new -= close_new

        # 5) Defects — different rates for new vs rework
        p_defect_new    = p_defect * 1.10
        p_defect_rework = p_defect * 0.70

        defects_new    = self.binomial(close_new,    p_defect_new)
        defects_rework = self.binomial(close_rework, p_defect_rework)
        defects = defects_new + defects_rework

        # Add to pipeline
        if p.rework_delay > 0:
            s.rework_pipeline[-1] += defects
        else:
            s.backlog_rework += defects

        # 6) Satisfaction
        processed_total = close_new + close_rework
        good = processed_total - defects

        s.satisfaction = clamp(
            s.satisfaction + p.sat_gain_per_good * good - p.sat_loss_per_defect * defects,
            0.0, 1.0
        )

        # 7) Churn
        sat_norm = clamp(s.satisfaction, 0.0, 1.0)
        churn_p = p.churn_min + (p.churn_max - p.churn_min) * (1.0 - sat_norm) ** p.churn_sensitivity

        churned = self.binomial(s.customers_active, churn_p)
        s.customers_active = max(0, s.customers_active - churned)

        # 8) Money & KPI
        kpi_closures = close_new + (close_rework if p.rework_counts_for_kpi else 0)
        quality_adjusted_kpi = max(0.0, kpi_closures - p.bonus_quality_weight * defects)

        bonus_paid = p.bonus_per_closure * quality_adjusted_kpi

        revenue = p.revenue_per_good_ticket * good
        cost_wages = p.wage_per_worker * p.n_workers
        cost_defects = p.rework_cost * defects + p.defect_penalty * defects

        profit = revenue - cost_wages - bonus_paid - cost_defects

        self.metrics.append(
            DayMetrics(
                day=day,
                arrivals_new=arrivals_new,
                arrivals_rework=arrivals_rework,
                closed_new=close_new,
                closed_rework=close_rework,
                defects=defects,
                backlog_new=s.backlog_new,
                backlog_rework=s.backlog_rework,
                satisfaction=s.satisfaction,
                customers_active=s.customers_active,
                bonus_paid=bonus_paid,
                revenue=revenue,
                cost_wages=cost_wages,
                cost_defects=cost_defects,
                profit=profit,
                avg_g=avg_g,
            )
        )

        s.day += 1



    def run(self) -> List[DayMetrics]:
        for _ in range(self.params.T):
            self.step()
        return self.metrics


# ---------- experiment runner helpers (students complete) ----------

def run_one(params: Params, seed: int) -> List[DayMetrics]:
    sim = Simulation(params=params, seed=seed)
    return sim.run()


def summarize_run(metrics: List[DayMetrics]) -> Dict[str, float]:
    """
    Return a few scalar summaries from one run (one seed).
    Students can add more.
    """
    final = metrics[-1]
    avg_profit = statistics.mean(m.profit for m in metrics)
    avg_closures = statistics.mean(m.closed_new + m.closed_rework for m in metrics)
    avg_defects = statistics.mean(m.defects for m in metrics)
    return {
        "avg_profit": avg_profit,
        "avg_closures": avg_closures,
        "avg_defects": avg_defects,
        "final_customers": float(final.customers_active),
        "final_satisfaction": float(final.satisfaction),
    }


def mean_ci(values: List[float]) -> Tuple[float, float, float]:
    """
    95% CI via normal approx: mean +/- 1.96 * s/sqrt(n)
    Fine for n=30 in exam context; bootstrap is an optional extension.
    """
    n = len(values)
    m = statistics.mean(values)
    if n < 2:
        return (m, m, m)
    s = statistics.stdev(values)
    half = 1.96 * s / math.sqrt(n)
    return (m, m - half, m + half)


def run_scenario(params: Params, seeds: List[int]) -> Dict[str, Tuple[float, float, float]]:
    """
    Run multiple seeds, return mean and CI for key outputs.
    Students should expand with more metrics as required.
    """
    summaries = [summarize_run(run_one(params, seed)) for seed in seeds]
    out: Dict[str, Tuple[float, float, float]] = {}
    for key in summaries[0].keys():
        vals = [s[key] for s in summaries]
        out[key] = mean_ci(vals)
    return out


if __name__ == "__main__":
    seeds = list(range(30))

    # Scenario 1: Baseline KPI = closures only
    p1 = Params(bonus_per_closure=8.0, bonus_quality_weight=0.0, defect_penalty=0.2)

    # Scenario 2: High-powered incentives
    p2 = Params(bonus_per_closure=16.0, bonus_quality_weight=0.0, defect_penalty=0.2)

    # Scenario 3: Quality-adjusted KPI (example fix)
    p3 = Params(bonus_per_closure=8.0, bonus_quality_weight=1.5, defect_penalty=0.2)


    for name, params in [("baseline", p1), ("high_bonus", p2), ("quality_kpi", p3)]:
        res = run_scenario(params, seeds)
        print(f"\nScenario: {name}")
        for k, (m, lo, hi) in res.items():
            print(f"  {k:>16s}: {m:10.3f}  (95% CI [{lo:10.3f}, {hi:10.3f}])")




import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List

# Optional: set a clean style once (you can comment out if you prefer default)
sns.set_style("whitegrid")
sns.set_context("talk", font_scale=1.05)


def plot_time_series_comparison(
    results: Dict[str, List[DayMetrics]],
    variables: List[str],
    title: str = "Simulation Outcomes Across Incentive Scenarios",
    figsize: tuple = (11, 9),
    colors: List[str] = None  # e.g. ["C0", "C1", "C2", "C3"]
) -> None:
    """
    Plot multiple time-series variables across scenarios using only matplotlib + seaborn.
    results = {"Baseline": [DayMetrics, ...], "High Bonus": [...], ...}
    """
    if colors is None:
        colors = sns.color_palette("deep", n_colors=len(results))

    n_vars = len(variables)
    fig, axes = plt.subplots(n_vars, 1, figsize=figsize, sharex=True, constrained_layout=True)
    if n_vars == 1:
        axes = [axes]

    days = np.arange(len(next(iter(results.values()))))  # assume all same length

    for ax, var in zip(axes, variables):
        for i, (scenario_name, metrics) in enumerate(results.items()):
            values = [getattr(m, var) for m in metrics]
            ax.plot(
                days, values,
                label=scenario_name,
                color=colors[i],
                linewidth=2.1,
                alpha=0.92
            )

        ax.set_ylabel(var.replace("_", " ").title())
        ax.tick_params(axis='y', labelcolor=colors[0])  # optional: color y-labels
        ax.grid(True, alpha=0.35, linestyle="--")

        # Only show legend on the first (top) plot to save space
        if ax == axes[0]:
            ax.legend(
                title="Scenario",
                loc="upper center",
                bbox_to_anchor=(0.5, 1.18),
                ncol=len(results),
                frameon=True,
                fontsize=10
            )

    axes[-1].set_xlabel("Day")
    fig.suptitle(title, fontsize=16, y=0.98, fontweight="bold")
    plt.show()


def collect_scenario_time_series(
    scenarios: Dict[str, Params],
    seed_for_plot: int = 42,
    use_single_run: bool = True
) -> Dict[str, List[DayMetrics]]:
    """
    Collect time-series data for plotting.
    - use_single_run=True → fast & clean curves (good for slides)
    - use_single_run=False → you can later extend to show variability
    """
    results = {}
    for name, params in scenarios.items():
        if use_single_run:
            # One clean run (fixed seed) → nice deterministic-looking curves
            sim = Simulation(params=params, seed=seed_for_plot)
            metrics = sim.run()
        else:
            # Placeholder: could average multiple runs, but kept simple here
            sim = Simulation(params=params, seed=seed_for_plot)
            metrics = sim.run()
        results[name] = metrics
    return results


def plot_gaming_and_defects_side_by_side(
    results: Dict[str, List[DayMetrics]],
    figsize: tuple = (12, 5.5)
) -> None:
    """Classic paired view: gaming level vs defects — strong visual for incentive distortion"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharex=True)

    colors = sns.color_palette("muted", n_colors=len(results))

    for i, (name, metrics) in enumerate(results.items()):
        days = np.arange(len(metrics))
        gaming = [m.avg_g for m in metrics]
        defects = [m.defects for m in metrics]

        ax1.plot(days, gaming, label=name, color=colors[i], linewidth=2.3)
        ax2.plot(days, defects, label=name, color=colors[i], linewidth=2.3, linestyle="--")

    ax1.set_title("Average Gaming Level (g)", fontsize=12, pad=10)
    ax1.set_ylabel("Gaming level (0 = honest, 1 = max gaming)")
    ax1.set_xlabel("Day")

    ax2.set_title("Daily Defects", fontsize=12, pad=10)
    ax2.set_ylabel("Number of defects")
    ax2.set_xlabel("Day")

    # Shared legend at the top
    fig.legend(
        *ax1.get_legend_handles_labels(),
        loc="upper center",
        ncol=len(results),
        bbox_to_anchor=(0.5, 1.04),
        frameon=True,
        fontsize=10
    )

    fig.suptitle("Gaming Behavior vs. Quality Defects Across Scenarios", fontsize=15, y=1.02)
    plt.show()


def plot_cumulative_profit(
    results: Dict[str, List[DayMetrics]],
    figsize: tuple = (10, 6)
) -> None:
    """Cumulative profit — shows long-run financial impact"""
    fig, ax = plt.subplots(figsize=figsize)

    for name, metrics in results.items():
        daily_profit = [m.profit for m in metrics]
        cum_profit = np.cumsum(daily_profit)
        ax.plot(
            np.arange(len(metrics)),
            cum_profit,
            label=name,
            linewidth=2.4,
            alpha=0.9
        )

    ax.set_xlabel("Day")
    ax.set_ylabel("Cumulative Profit")
    ax.set_title("Cumulative Profit — Incentive Design Comparison", fontsize=14)
    ax.legend(frameon=True, loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.show()




if __name__ == "__main__":
    # Your scenarios (same as before, just nicer names for plots)
    scenarios = {
        "Baseline\n(closures only)": Params(
            bonus_per_closure=8.0, bonus_quality_weight=0.0, defect_penalty=0.2
        ),
        "High-powered\nbonus": Params(
            bonus_per_closure=16.0, bonus_quality_weight=0.0, defect_penalty=0.2
        ),
        "Quality-adjusted\nKPI": Params(
            bonus_per_closure=8.0, bonus_quality_weight=1.5, defect_penalty=0.2
        ),
    }

    # Collect clean time series (single run per scenario → nice visuals)
    ts_results = collect_scenario_time_series(scenarios, seed_for_plot=42)

    # Plot 1: Multi-variable overview
    plot_time_series_comparison(
        ts_results,
        variables=["avg_g", "defects", "satisfaction", "profit", "customers_active"],
        title="Incentive Structures: Behavior, Quality, Customers & Profit",
        figsize=(12, 11)
    )

    # Plot 2: Focused gaming vs defects (very telling for your story)
    plot_gaming_and_defects_side_by_side(ts_results)

    # Plot 3: Money bottom line
    plot_cumulative_profit(ts_results)

