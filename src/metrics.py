"""مؤشرات الوباء: إجمالي المصابين، الذروة، زمن الذروة، معدل الهجوم، والمدة."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .epidemic import SimulationResult


@dataclass
class EpidemicMetrics:
    """Scientific performance metrics for one simulation run."""

    total_infected: int
    peak_infected: int
    time_to_peak: Optional[int]
    epidemic_duration: Optional[int]
    final_infection_proportion: float
    max_infection_proportion: float
    attack_rate: float
    final_S: int
    final_I: int
    final_R: int
    n: int
    had_epidemic: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_series(self) -> pd.Series:
        return pd.Series(self.to_dict())

#الدالة
def compute_metrics(result: SimulationResult) -> EpidemicMetrics:
    """
    Compute epidemic metrics from a SimulationResult.

    Handles edge cases:
    - No initial infections → no epidemic, all metrics zero / None.
    - Epidemic still ongoing at max_steps → duration = recorded length.
    """
    history = result.history
    n = result.n

    if history.empty:
        return EpidemicMetrics(
            total_infected=0,
            peak_infected=0,
            time_to_peak=None,
            epidemic_duration=None,
            final_infection_proportion=0.0,
            max_infection_proportion=0.0,
            attack_rate=0.0,
            final_S=n,
            final_I=0,
            final_R=0,
            n=n,
            had_epidemic=False,
        )

    final_row = history.iloc[-1]
    final_S = int(final_row["S"])
    final_I = int(final_row["I"])
    final_R = int(final_row["R"])

    # Total ever infected = those who left S
    total_infected = n - final_S

    peak_infected = int(history["I"].max())
    if peak_infected > 0:
        time_to_peak: Optional[int] = int(history.loc[history["I"].idxmax(), "time"])
    else:
        time_to_peak = None

    # Epidemic duration: last time with I > 0
    infected_mask = history["I"] > 0
    if infected_mask.any():
        last_infected_time = int(history.loc[infected_mask, "time"].iloc[-1])
        first_infected_time = int(history.loc[infected_mask, "time"].iloc[0])
        # If epidemic ended (final I == 0), duration is last_infected_time
        # (from start).  If still ongoing, use last recorded time.
        if final_I == 0:
            epidemic_duration: Optional[int] = last_infected_time - first_infected_time + 1
        else:
            epidemic_duration = int(history["time"].iloc[-1]) - first_infected_time + 1
    else:
        epidemic_duration = None

    final_prop = total_infected / n if n > 0 else 0.0
    max_prop = peak_infected / n if n > 0 else 0.0

    # An "epidemic" occurred if more than the seed set became infected,
    # or simply if anyone was ever infected.
    had_epidemic = total_infected > 0

    return EpidemicMetrics(
        total_infected=total_infected,
        peak_infected=peak_infected,
        time_to_peak=time_to_peak,
        epidemic_duration=epidemic_duration,
        final_infection_proportion=final_prop,
        max_infection_proportion=max_prop,
        attack_rate=final_prop,
        final_S=final_S,
        final_I=final_I,
        final_R=final_R,
        n=n,
        had_epidemic=had_epidemic,
    )


def aggregate_histories(
    histories: list[pd.DataFrame],
    confidence: float = 0.95,
) -> pd.DataFrame:
    """
    Aggregate multiple independent run histories into mean ± std and CI.

    Parameters
    ----------
    histories : list of DataFrames
        Each must have columns time, S, I, R.
    confidence : float
        Confidence level for the normal-approximation CI (default 95 %).

    Returns
    -------
    DataFrame with columns:
        time, S_mean, S_std, S_ci_low, S_ci_high,
        I_mean, I_std, I_ci_low, I_ci_high,
        R_mean, R_std, R_ci_low, R_ci_high,
        n_runs
    """
    if not histories:
        raise ValueError("No histories provided for aggregation")

    # Align on time by outer-joining and forward-filling terminal states
    max_time = max(int(h["time"].max()) for h in histories)
    n_runs = len(histories)

    # Use z-score for normal approximation
    from scipy import stats

    z = float(stats.norm.ppf(0.5 + confidence / 2.0))

    records = []
    for t in range(max_time + 1):
        s_vals, i_vals, r_vals = [], [], []
        for h in histories:
            row = h.loc[h["time"] == t]
            if row.empty:
                # After epidemic ended early — use last known state
                last = h.iloc[-1]
                s_vals.append(int(last["S"]))
                i_vals.append(int(last["I"]))
                r_vals.append(int(last["R"]))
            else:
                s_vals.append(int(row["S"].iloc[0]))
                i_vals.append(int(row["I"].iloc[0]))
                r_vals.append(int(row["R"].iloc[0]))

        s_arr = np.array(s_vals, dtype=float)
        i_arr = np.array(i_vals, dtype=float)
        r_arr = np.array(r_vals, dtype=float)

        def _stats(arr: np.ndarray) -> Dict[str, float]:
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if n_runs > 1 else 0.0
            se = std / np.sqrt(n_runs) if n_runs > 0 else 0.0
            return {
                "mean": mean,
                "std": std,
                "ci_low": mean - z * se,
                "ci_high": mean + z * se,
            }

        ss, ii, rr = _stats(s_arr), _stats(i_arr), _stats(r_arr)
        records.append(
            {
                "time": t,
                "S_mean": ss["mean"],
                "S_std": ss["std"],
                "S_ci_low": ss["ci_low"],
                "S_ci_high": ss["ci_high"],
                "I_mean": ii["mean"],
                "I_std": ii["std"],
                "I_ci_low": ii["ci_low"],
                "I_ci_high": ii["ci_high"],
                "R_mean": rr["mean"],
                "R_std": rr["std"],
                "R_ci_low": rr["ci_low"],
                "R_ci_high": rr["ci_high"],
                "n_runs": n_runs,
            }
        )

    return pd.DataFrame(records)
