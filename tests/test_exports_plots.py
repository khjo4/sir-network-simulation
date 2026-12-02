"""CSV export, chart building, graph reuse, and scientific summaries."""

from __future__ import annotations

import json

import networkx as nx
import pandas as pd
import pytest

from src.epidemic import EpidemicSimulation, SimulationConfig, SimulationResult
from src.experiments import ExperimentResult, ExperimentRunner
from src.metrics import aggregate_histories, compute_metrics
from src.network import NetworkGenerator
from src.plots import (
    plot_aggregated_sir,
    plot_attack_rate_by_network,
    plot_comparison_curves,
    plot_degree_distribution,
    plot_metrics_bars,
    plot_network,
    plot_sensitivity_heatmap,
    plot_sir_curves,
)


def _cfg(**overrides) -> SimulationConfig:
    params = dict(
        n=24,
        beta=0.25,
        gamma=0.2,
        initial_infected=1,
        max_steps=8,
        seed=4,
        network_type="erdos_renyi",
        network_params={"p": 0.12},
    )
    params.update(overrides)
    return SimulationConfig(**params)


def _result_with_degree(avg: float, *, connected: bool, infected_left: bool) -> SimulationResult:
    final_i = 2 if infected_left else 0
    history = pd.DataFrame(
        {
            "time": [0, 5],
            "S": [9, 4 if infected_left else 6],
            "I": [1, final_i],
            "R": [0, 4 if infected_left else 4],
            "new_infections": [1, 0],
            "new_recoveries": [0, 0],
        }
    )
    return SimulationResult(
        history=history,
        config=SimulationConfig(n=10, beta=0.3, gamma=0.1, max_steps=5, seed=1),
        final_states={},
        infection_times={},
        recovery_times={},
        network_stats={
            "average_degree": avg,
            "is_connected": connected,
            "average_clustering": 0.0,
            "density": 0.1,
        },
    )


class TestGraphReuse:
    def test_ready_graph_is_simulated_discarded_graph_is_not(self):
        ready, _ = NetworkGenerator.generate("erdos_renyi", 22, seed=3, p=0.3)
        cfg = _cfg(n=22, seed=3, network_params={"p": 0.01}, max_steps=4)
        runner = ExperimentRunner(base_seed=3)

        reused = runner.run_single(cfg, graph=ready)
        assert reused.graph is ready
        assert set(reused.final_states) == set(ready.nodes())
        assert set(reused.graph.edges()) == set(ready.edges())

        generated = runner.run_single(cfg)
        alone, _ = NetworkGenerator.generate("erdos_renyi", 22, seed=3, p=0.01)
        assert generated.graph is not ready
        assert set(generated.graph.edges()) == set(alone.edges())
        assert set(generated.graph.edges()) != set(ready.edges())

    def test_repeated_runs_reuse_the_same_object(self):
        ready, _ = NetworkGenerator.generate("watts_strogatz", 20, seed=2, k=4, p=0.1)
        cfg = _cfg(
            n=20,
            seed=2,
            network_type="watts_strogatz",
            network_params={"k": 4, "p": 0.1},
            max_steps=4,
        )
        exp = ExperimentRunner(base_seed=2).run_repeated(cfg, n_repetitions=3, graph=ready)
        assert all(result.graph is ready for result in exp.raw_results)

    def test_without_reuse_each_replicate_has_its_own_graph(self):
        cfg = _cfg(max_steps=3)
        exp = ExperimentRunner(base_seed=4).run_repeated(cfg, n_repetitions=3)
        assert len({id(result.graph) for result in exp.raw_results}) == 3


class TestScientificSummaries:
    def test_mean_degree_disconnected_and_censored_counts(self):
        low = _result_with_degree(2.0, connected=True, infected_left=False)
        high = _result_with_degree(6.0, connected=False, infected_left=True)
        reference = NetworkGenerator.compute_stats(nx.path_graph(4), "erdos_renyi", {})
        exp = ExperimentResult(
            raw_results=[low, high],
            aggregated_history=pd.DataFrame({"time": [0]}),
            metrics_per_run=[],
            mean_metrics={},
            std_metrics={},
            config=SimulationConfig(n=10, seed=1),
            network_stats=reference,
            n_repetitions=2,
        )
        assert exp.average_degree_across_runs() == pytest.approx(4.0)
        assert exp.network_stats.average_degree != pytest.approx(4.0)
        assert exp.disconnected_run_count() == 1
        assert exp.censored_run_count() == 1
        assert low.reached_step_limit() is False
        assert high.reached_step_limit() is True

    def test_repeated_mean_degree_matches_every_replicate(self):
        cfg = _cfg(n=28, network_params={"p": 0.2}, max_steps=3, seed=8)
        exp = ExperimentRunner(base_seed=8).run_repeated(cfg, n_repetitions=4)
        degrees = [result.network_stats["average_degree"] for result in exp.raw_results]
        assert exp.average_degree_across_runs() == pytest.approx(float(sum(degrees) / len(degrees)))
        assert exp.network_stats.average_degree == pytest.approx(degrees[-1])

    def test_step_limit_on_a_live_run(self):
        graph = nx.complete_graph(8)
        ongoing = SimulationConfig(
            n=8, beta=1.0, gamma=0.0, initial_infected=1, max_steps=2, seed=0
        )
        finished = SimulationConfig(
            n=8, beta=0.0, gamma=1.0, initial_infected=2, max_steps=5, seed=0
        )
        still_going = EpidemicSimulation(ongoing, graph).run()
        done = EpidemicSimulation(finished, graph).run()
        assert still_going.reached_step_limit() is True
        assert still_going.graph is graph
        assert done.reached_step_limit() is False

    def test_sensitivity_heatmap_uses_matched_degree(self):
        n = 30
        target = 4.0
        comparable = NetworkGenerator.comparable_parameters(n, target)
        for net_type in ("erdos_renyi", "watts_strogatz", "barabasi_albert"):
            resolved = ExperimentRunner.matched_network_params(
                n, net_type, target_avg_degree=target
            )
            expected = {k: v for k, v in comparable[net_type].items() if k != "n"}
            assert resolved == expected
        explicit = ExperimentRunner.matched_network_params(n, "erdos_renyi", {"p": 0.2})
        assert explicit == {"p": 0.2}
        er = ExperimentRunner.matched_network_params(n, "erdos_renyi", {})
        assert er["p"] == pytest.approx(target / (n - 1))
        assert er["p"] != pytest.approx(0.05)

        df = ExperimentRunner(base_seed=1).sensitivity_analysis(
            n=n,
            network_type="erdos_renyi",
            beta_values=[0.2],
            gamma_values=[0.2],
            max_steps=2,
            n_repetitions=1,
            seed=1,
            target_avg_degree=target,
        )
        params = ExperimentRunner.matched_network_params(n, "erdos_renyi", target_avg_degree=target)
        graph, _ = NetworkGenerator.generate("erdos_renyi", n, seed=1, **params)
        average = sum(degree for _, degree in graph.degree()) / n
        assert df.iloc[0]["avg_degree_mean"] == pytest.approx(average)
        assert abs(average - target) < abs(
            sum(degree for _, degree in NetworkGenerator.generate("erdos_renyi", n, seed=1, p=0.05)[0].degree()) / n
            - target
        )


class TestExports:
    def test_timeseries_metrics_config_and_comparison(self, tmp_path):
        runner = ExperimentRunner(base_seed=4)
        cfg = _cfg(max_steps=6)
        result = runner.run_single(cfg)

        timeseries = ExperimentRunner.export_timeseries_csv(result, tmp_path / "ts.csv")
        frame = pd.read_csv(timeseries)
        assert list(frame["time"]) == list(result.history["time"])
        assert {"S", "I", "R"} <= set(frame.columns)

        exp = runner.run_repeated(cfg, n_repetitions=2)
        repeated = ExperimentRunner.export_timeseries_csv(exp, tmp_path / "mean.csv")
        assert "I_mean" in pd.read_csv(repeated).columns
        metrics = ExperimentRunner.export_metrics_csv(exp, tmp_path / "metrics.csv")
        metrics_frame = pd.read_csv(metrics)
        assert len(metrics_frame) == 2
        assert "attack_rate" in metrics_frame.columns

        config_path = ExperimentRunner.export_config_json(
            result.config,
            tmp_path / "config.json",
            extra={"metrics": compute_metrics(result).to_dict(), "n_repetitions": 1},
        )
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        assert payload["config"]["beta"] == result.config.beta
        assert payload["config"]["n"] == result.config.n
        assert payload["config"]["seed"] == result.config.seed
        assert payload["config"]["network_type"] == result.config.network_type
        assert payload["metadata"]["n_repetitions"] == 1

        low = _result_with_degree(2.0, connected=True, infected_left=False)
        high = _result_with_degree(6.0, connected=False, infected_left=True)
        comparison_exp = ExperimentResult(
            raw_results=[low, high],
            aggregated_history=pd.DataFrame({"time": [0]}),
            metrics_per_run=[],
            mean_metrics={"attack_rate": 0.4},
            std_metrics={"attack_rate": 0.1},
            config=SimulationConfig(n=10, seed=1, network_type="erdos_renyi"),
            network_stats=NetworkGenerator.compute_stats(nx.path_graph(4), "erdos_renyi", {}),
            n_repetitions=2,
        )
        comparison_path = ExperimentRunner.export_comparison_csv(
            {"erdos_renyi": comparison_exp},
            tmp_path / "comparison.csv",
        )
        exported = pd.read_csv(comparison_path).iloc[0]
        assert exported["avg_degree"] == pytest.approx(4.0)
        assert exported["n_disconnected_runs"] == 1
        assert exported["n_censored_runs"] == 1
        assert exported["attack_rate_mean"] == pytest.approx(0.4)


class TestPlots:
    def _hover_degrees(self, fig):
        parsed = []
        for trace in fig.data:
            texts = getattr(trace, "text", None)
            if texts is None or isinstance(texts, str) and "الدرجة:" not in texts:
                if isinstance(texts, str) and "الدرجة:" in texts:
                    texts = [texts]
                else:
                    continue
            if isinstance(texts, str):
                texts = [texts]
            for raw in texts:
                if not isinstance(raw, str) or "الدرجة:" not in raw:
                    continue
                node = int(raw.split("<br>", 1)[0].replace("الوكيل", "").strip())
                degree = int(raw.rsplit("الدرجة:", 1)[-1].strip())
                parsed.append((node, degree))
        return parsed

    def test_sampled_drawing_uses_full_graph_degree(self):
        graph = nx.star_graph(40)
        fig = plot_network(graph, max_display_nodes=12, seed=1)
        parsed = self._hover_degrees(fig)
        assert parsed
        shown = [node for node, _degree in parsed]
        induced = graph.subgraph(shown)
        assert any(degree != induced.degree(node) for node, degree in parsed)
        for node, degree in parsed:
            assert degree == graph.degree(node)
        assert "درجة الشبكة الكاملة" in fig.layout.title.text

    def test_chart_builders_return_figures(self):
        graph, _ = NetworkGenerator.generate("watts_strogatz", 18, seed=1, k=4, p=0.1)
        cfg = SimulationConfig(
            n=18,
            beta=0.3,
            gamma=0.15,
            initial_infected=1,
            max_steps=12,
            seed=1,
            network_type="watts_strogatz",
            network_params={"k": 4, "p": 0.1},
        )
        result = EpidemicSimulation(cfg, graph).run()
        curves = plot_sir_curves(result.history)
        assert len(curves.data) >= 3

        aggregated = aggregate_histories([result.history, result.history])
        band = plot_aggregated_sir(aggregated)
        assert len(band.data) >= 3

        comparison = plot_comparison_curves(
            {"erdos_renyi": aggregated, "watts_strogatz": aggregated}
        )
        assert len(comparison.data) == 2

        heatmap = plot_sensitivity_heatmap(
            pd.DataFrame(
                {
                    "beta": [0.1, 0.2],
                    "gamma": [0.1, 0.1],
                    "attack_rate_mean": [0.2, 0.5],
                }
            )
        )
        assert heatmap.data

        bars = plot_metrics_bars(
            pd.DataFrame(
                {
                    "network_type": ["erdos_renyi", "watts_strogatz", "barabasi_albert"],
                    "attack_rate_mean": [0.2, 0.4, 0.6],
                    "peak_infected_mean": [3, 5, 7],
                    "time_to_peak_mean": [2, 4, 3],
                }
            )
        )
        assert len(bars.data) == 3

        by_network = plot_attack_rate_by_network(
            pd.DataFrame(
                {
                    "network_type": ["erdos_renyi", "erdos_renyi", "barabasi_albert"],
                    "beta": [0.1, 0.3, 0.1],
                    "attack_rate_mean": [0.1, 0.4, 0.2],
                    "attack_rate_std": [0.01, 0.02, 0.01],
                }
            )
        )
        assert len(by_network.data) == 2
        distribution = plot_degree_distribution({1: 4, 3: 2})
        assert distribution.data
