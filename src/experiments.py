"""إطار التجارب: تشغيل مفرد، تكرارات، مقارنة شبكات، وتحليل حساسية."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .epidemic import EpidemicSimulation, SimulationConfig, SimulationResult
from .metrics import EpidemicMetrics, aggregate_histories, compute_metrics
from .network import NetworkGenerator, NetworkType, NetworkStats


@dataclass
class ExperimentResult:
    """
    نتائج تجربة متعددة التكرارات (Multi-replication Experiment Result).

    Attributes
    ----------
    raw_results : list of SimulationResult
        Individual-run results (never mixed with averages).
    aggregated_history : DataFrame
        Mean / std / CI time series.
    metrics_per_run : list of EpidemicMetrics
        Metrics computed per individual run.
    mean_metrics : dict
        Mean of scalar metrics across runs.
    std_metrics : dict
        Std of scalar metrics across runs.
    config : SimulationConfig
        Base configuration used.
    network_stats : NetworkStats, optional
        Statistics of the last generated network (reference only).
        Average degree across every replicate is
        ``average_degree_across_runs``.
    n_repetitions : int
        Number of independent replications.
    """

    raw_results: List[SimulationResult]
    aggregated_history: pd.DataFrame
    metrics_per_run: List[EpidemicMetrics]
    mean_metrics: Dict[str, float]
    std_metrics: Dict[str, float]
    config: SimulationConfig
    network_stats: Optional[NetworkStats] = None
    n_repetitions: int = 1
    label: str = ""

    def metrics_dataframe(self) -> pd.DataFrame:
        """Return per-run metrics as a DataFrame."""
        return pd.DataFrame([m.to_dict() for m in self.metrics_per_run])

    def average_degree_across_runs(self) -> Optional[float]:
        """Mean of each replicate's average degree, not the last graph only."""
        vals = [
            float(result.network_stats["average_degree"])
            for result in self.raw_results
            if result.network_stats is not None
            and result.network_stats.get("average_degree") is not None
        ]
        if vals:
            return float(np.mean(vals))
        if self.network_stats is not None:
            return float(self.network_stats.average_degree)
        return None

    def disconnected_run_count(self) -> int:
        """How many replicates produced a disconnected network."""
        return sum(
            1
            for result in self.raw_results
            if result.network_stats is not None
            and not result.network_stats.get("is_connected", True)
        )

    def censored_run_count(self) -> int:
        """Replicates that hit max_steps while infected nodes remained."""
        return sum(1 for result in self.raw_results if result.reached_step_limit())

    def summary_table(self) -> pd.DataFrame:
        """Compact summary: mean ± std for key metrics."""
        rows = []
        for key in (
            "total_infected",
            "peak_infected",
            "time_to_peak",
            "epidemic_duration",
            "attack_rate",
            "final_infection_proportion",
            "max_infection_proportion",
        ):
            rows.append(
                {
                    "metric": key,
                    "mean": self.mean_metrics.get(key),
                    "std": self.std_metrics.get(key),
                }
            )
        return pd.DataFrame(rows)


class ExperimentRunner:
    """
    Orchestrates simulation experiments with independent random seeds.
    """

    def __init__(self, base_seed: int = 42) -> None:
        self.base_seed = base_seed

    # ------------------------------------------------------------------
    # Single run
    # ------------------------------------------------------------------

    def run_single(
        self,
        config: SimulationConfig,
        seed: Optional[int] = None,
        graph: Any = None,
    ) -> SimulationResult:
        """
        Run one simulation.

        Parameters
        ----------
        config : SimulationConfig
        seed : int, optional
            Overrides config.seed for epidemic randomness.
        graph : nx.Graph, optional
            If provided, use this exact network (same object topology)
            instead of generating a new one.
        """
        import networkx as nx

        run_seed = seed if seed is not None else config.seed
        cfg = SimulationConfig(**{**config.to_dict(), "seed": run_seed})

        if graph is not None:
            if not isinstance(graph, nx.Graph):
                raise TypeError("graph must be a NetworkX Graph")
            if graph.number_of_nodes() != cfg.n:
                raise ValueError(
                    f"الشبكة الجاهزة فيها {graph.number_of_nodes()} عقدة "
                    f"بينما الإعدادات تطلب n={cfg.n}"
                )
            params = dict(cfg.network_params)
            params["n"] = cfg.n
            params["seed"] = run_seed
            params["reused_graph"] = True
        else:
            graph, params = NetworkGenerator.generate(
                cfg.network_type,
                cfg.n,
                seed=run_seed,
                **cfg.network_params,
            )
            cfg.n = graph.number_of_nodes()

        sim = EpidemicSimulation(cfg, graph)
        result = sim.run()

        stats = NetworkGenerator.compute_stats(
            graph,
            network_type=cfg.network_type,
            parameters=params,
        )
        result.network_stats = stats.to_dict()
        return result

    # ------------------------------------------------------------------
    # Repeated experiments
    # ------------------------------------------------------------------
    #تشغيل متعدد التكرارات، بتاخد الإعدادات والعدد والتقدير والشبكة والعلامة استخدم المونت كارلو للحصول على نتائج موثوقة.
    def run_repeated(
        self,
        config: SimulationConfig,
        n_repetitions: int = 10,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        label: str = "",
        graph: Any = None,
    ) -> ExperimentResult:
        """
        Run *n_repetitions* independent simulations with distinct seeds.

        Each replication uses seed = base_seed + i for epidemic randomness.
        If *graph* is provided, the same topology is reused every repetition.
        """
        if n_repetitions < 1:
            raise ValueError("n_repetitions must be ≥ 1")

        raw: List[SimulationResult] = []
        metrics_list: List[EpidemicMetrics] = []
        last_stats: Optional[NetworkStats] = None

        for i in range(n_repetitions):
            seed = (self.base_seed if config.seed is None else config.seed) + i
            result = self.run_single(config, seed=seed, graph=graph)
            raw.append(result)
            metrics_list.append(compute_metrics(result))
            if result.network_stats is not None:
                # Reconstruct NetworkStats-like dict; keep last
                last_stats = NetworkStats(
                    **{
                        k: v
                        for k, v in result.network_stats.items()
                        if k != "degree_distribution"
                    },
                    degree_distribution={
                        int(k): v
                        for k, v in result.network_stats.get(
                            "degree_distribution", {}
                        ).items()
                    },
                )
            if progress_callback is not None:
                progress_callback(i + 1, n_repetitions)

        histories = [r.history for r in raw]
        aggregated = aggregate_histories(histories)

        mean_m, std_m = self._aggregate_metrics(metrics_list)
        # Snapshot so a later edit of the caller's config cannot rewrite
        # the record of the run that was actually stored.
        stored_config = SimulationConfig(**config.to_dict())

        return ExperimentResult(
            raw_results=raw,
            aggregated_history=aggregated,
            metrics_per_run=metrics_list,
            mean_metrics=mean_m,
            std_metrics=std_m,
            config=stored_config,
            network_stats=last_stats,
            n_repetitions=n_repetitions,
            label=label or stored_config.network_type,
        )

    # ------------------------------------------------------------------
    # Network comparison
    # ------------------------------------------------------------------

    def compare_networks( #مقارنة الشبكات الثلاثة، بتاخد العدد والبيتا والجاما والمصابين الأوائل والحد الأقصى للخطوات والدرجة المستهدفة والعدد والتقدير والشبكة والعلامة.
        self,
        n: int = 100,
        beta: float = 0.3,
        gamma: float = 0.1,
        initial_infected: int = 1,
        max_steps: int = 100,
        target_avg_degree: float = 4.0,
        n_repetitions: int = 10,
        seed: int = 42,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, ExperimentResult]:
        """
        Compare the three network topologies under identical epidemic
        parameters and comparable average degrees.
        """
        comparable = NetworkGenerator.comparable_parameters(n, target_avg_degree)
        results: Dict[str, ExperimentResult] = {}

        for net_type, params in comparable.items():
            cfg = SimulationConfig(
                n=n,
                beta=beta,
                gamma=gamma,
                initial_infected=initial_infected,
                max_steps=max_steps,
                seed=seed,
                network_type=net_type,
                network_params={k: v for k, v in params.items() if k != "n"},
            )

            def _cb(done: int, total: int, nt: str = net_type) -> None:
                if progress_callback is not None:
                    progress_callback(nt, done, total)

            exp = self.run_repeated(
                cfg,
                n_repetitions=n_repetitions,
                progress_callback=_cb,
                label=net_type,
            )
            results[net_type] = exp

        return results

    # ------------------------------------------------------------------
    # Sensitivity analysis
    # ------------------------------------------------------------------

    def sensitivity_analysis( #تحليل الحساسية، بتاخد العدد والشبكة والبيتا والجاما والمصابين الأوائل والحد الأقصى للخطوات والعدد والتقدير والشبكة والعلامة والدرجة المستهدفة والتقدير والشبكة والعلامة.
        self,
        n: int = 80,
        network_type: str = "watts_strogatz",
        network_params: Optional[Dict[str, Any]] = None,
        beta_values: Optional[Sequence[float]] = None,
        gamma_values: Optional[Sequence[float]] = None,
        initial_infected: int = 1,
        max_steps: int = 80,
        n_repetitions: int = 5,
        seed: int = 42,
        target_avg_degree: float = 4.0,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> pd.DataFrame:
        """
        Sweep β and γ and record mean attack rate / peak / time-to-peak.

        When ``network_params`` is omitted, ER / WS / BA parameters are
        chosen to share ``target_avg_degree`` so topology is not confounded
        by different densities.

        Returns a tidy DataFrame suitable for heatmaps and tables.
        """
        beta_values = list(beta_values) if beta_values is not None else [0.1, 0.2, 0.3, 0.5]
        gamma_values = list(gamma_values) if gamma_values is not None else [0.05, 0.1, 0.2, 0.4]
        network_params = ExperimentRunner.matched_network_params(
            n,
            network_type,
            network_params,
            target_avg_degree=target_avg_degree,
        )

        rows: List[Dict[str, Any]] = []
        total = len(beta_values) * len(gamma_values)
        done = 0

        for beta in beta_values:
            for gamma in gamma_values:
                cfg = SimulationConfig(
                    n=n,
                    beta=beta,
                    gamma=gamma,
                    initial_infected=initial_infected,
                    max_steps=max_steps,
                    seed=seed,
                    network_type=network_type,
                    network_params=network_params,
                )
                exp = self.run_repeated(cfg, n_repetitions=n_repetitions)
                rows.append(
                    {
                        "beta": beta,
                        "gamma": gamma,
                        "network_type": network_type,
                        "attack_rate_mean": exp.mean_metrics.get("attack_rate", 0.0),
                        "attack_rate_std": exp.std_metrics.get("attack_rate", 0.0),
                        "peak_infected_mean": exp.mean_metrics.get("peak_infected", 0.0),
                        "peak_infected_std": exp.std_metrics.get("peak_infected", 0.0),
                        "time_to_peak_mean": exp.mean_metrics.get("time_to_peak"),
                        "epidemic_duration_mean": exp.mean_metrics.get(
                            "epidemic_duration"
                        ),
                        "avg_degree_mean": exp.average_degree_across_runs(),
                        "n_repetitions": n_repetitions,
                    }
                )
                done += 1
                if progress_callback is not None:
                    progress_callback(done, total)

        return pd.DataFrame(rows)

    def sensitivity_by_network(
        self,
        n: int = 80,
        beta_values: Optional[Sequence[float]] = None,
        gamma: float = 0.1,
        target_avg_degree: float = 4.0,
        initial_infected: int = 1,
        max_steps: int = 80,
        n_repetitions: int = 5,
        seed: int = 42,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> pd.DataFrame:
        """Sweep β across all three network types (fixed γ)."""
        beta_values = list(beta_values) if beta_values is not None else [
            0.1, 0.2, 0.3, 0.5, 0.7
        ]
        comparable = NetworkGenerator.comparable_parameters(n, target_avg_degree)

        rows: List[Dict[str, Any]] = []
        total = len(beta_values) * len(comparable)
        done = 0

        for net_type, params in comparable.items():
            for beta in beta_values:
                cfg = SimulationConfig(
                    n=n,
                    beta=beta,
                    gamma=gamma,
                    initial_infected=initial_infected,
                    max_steps=max_steps,
                    seed=seed,
                    network_type=net_type,
                    network_params={k: v for k, v in params.items() if k != "n"},
                )
                exp = self.run_repeated(cfg, n_repetitions=n_repetitions)
                rows.append(
                    {
                        "beta": beta,
                        "gamma": gamma,
                        "network_type": net_type,
                        "attack_rate_mean": exp.mean_metrics.get("attack_rate", 0.0),
                        "attack_rate_std": exp.std_metrics.get("attack_rate", 0.0),
                        "peak_infected_mean": exp.mean_metrics.get("peak_infected", 0.0),
                        "time_to_peak_mean": exp.mean_metrics.get("time_to_peak"),
                        "n_repetitions": n_repetitions,
                    }
                )
                done += 1
                if progress_callback is not None:
                    progress_callback(done, total)

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Export helpers
    # ------------------------------------------------------------------

    @staticmethod
    def export_timeseries_csv(
        result: SimulationResult | ExperimentResult,
        path: str | Path,
    ) -> Path:
        """Export time-series to CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(result, ExperimentResult):
            result.aggregated_history.to_csv(path, index=False)
        else:
            result.history.to_csv(path, index=False)
        return path

    @staticmethod
    def export_metrics_csv(
        result: ExperimentResult,
        path: str | Path,
    ) -> Path:
        """Export per-run metrics to CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        result.metrics_dataframe().to_csv(path, index=False)
        return path

    @staticmethod
    def export_comparison_csv(
        comparison: Dict[str, ExperimentResult],
        path: str | Path,
    ) -> Path:
        """Export network-comparison summary table to CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for net_type, exp in comparison.items():
            row: Dict[str, Any] = {"network_type": net_type}
            row.update({f"{k}_mean": v for k, v in exp.mean_metrics.items()})
            row.update({f"{k}_std": v for k, v in exp.std_metrics.items()})
            row["n_repetitions"] = exp.n_repetitions
            if exp.network_stats is not None:
                row["avg_degree"] = exp.average_degree_across_runs()
                row["avg_clustering"] = exp.network_stats.average_clustering
                row["density"] = exp.network_stats.density
                row["n_disconnected_runs"] = exp.disconnected_run_count()
                row["n_censored_runs"] = exp.censored_run_count()
            rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    @staticmethod
    def export_network_stats_csv(
        stats: NetworkStats,
        path: str | Path,
    ) -> Path:
        """Export network statistics to CSV (one-row summary)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        d = stats.to_dict()
        # Flatten — drop nested degree_distribution for the summary row
        deg = d.pop("degree_distribution", {})
        d.pop("parameters", None)
        pd.DataFrame([d]).to_csv(path, index=False)
        # Also write degree distribution alongside
        deg_path = path.with_name(path.stem + "_degree_distribution.csv")
        pd.DataFrame(
            [{"degree": int(k), "count": v} for k, v in deg.items()]
        ).to_csv(deg_path, index=False)
        return path

    @staticmethod
    def export_config_json(
        config: SimulationConfig,
        path: str | Path,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Export experiment configuration / metadata as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {"config": config.to_dict()}
        if extra:
            payload["metadata"] = extra
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def matched_network_params(
        n: int,
        network_type: str,
        network_params: Optional[Dict[str, Any]] = None,
        target_avg_degree: float = 4.0,
    ) -> Dict[str, Any]:
        """
        Parameters for a β × γ sweep.

        Explicit parameters are preserved. Otherwise ER, WS, and BA are
        parameterised to the same target average degree so a heatmap for
        one topology can be compared with the others.
        """
        if network_params:
            return {k: v for k, v in network_params.items() if k != "n"}
        nt = NetworkType.from_string(str(network_type)).value
        comparable = NetworkGenerator.comparable_parameters(n, target_avg_degree)#بتحوّل الدرجة المستهدفة لـ p و k و m حتى تكون المقارنة عادلة.
        return {k: v for k, v in comparable[nt].items() if k != "n"}

    @staticmethod
    def _aggregate_metrics(
        metrics_list: List[EpidemicMetrics],
    ) -> tuple[Dict[str, float], Dict[str, float]]:
        """Compute mean and std of scalar metrics across runs."""
        if not metrics_list:
            return {}, {}

        keys = [
            "total_infected",
            "peak_infected",
            "time_to_peak",
            "epidemic_duration",
            "final_infection_proportion",
            "max_infection_proportion",
            "attack_rate",
            "final_S",
            "final_I",
            "final_R",
        ]
        mean_m: Dict[str, float] = {}
        std_m: Dict[str, float] = {}

        for key in keys:
            vals = []
            for m in metrics_list:
                v = getattr(m, key)
                if v is not None:
                    vals.append(float(v))
            if vals:
                arr = np.array(vals, dtype=float)
                mean_m[key] = float(arr.mean())
                std_m[key] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            else:
                mean_m[key] = float("nan")
                std_m[key] = float("nan")

        return mean_m, std_m
