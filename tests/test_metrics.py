"""Tests for epidemic performance metrics."""

import pytest
import networkx as nx
import pandas as pd
import numpy as np

from src.epidemic import (
    EpidemicSimulation,
    SimulationConfig,
    SimulationResult,
)
from src.metrics import compute_metrics, aggregate_histories, EpidemicMetrics
from src.network import NetworkGenerator
from src.experiments import ExperimentRunner


def _run(n=40, beta=0.3, gamma=0.1, seed=42, initial_infected=2, max_steps=60):
    g, _ = NetworkGenerator.generate("watts_strogatz", n, seed=seed, k=4, p=0.15)
    cfg = SimulationConfig(
        n=n,
        beta=beta,
        gamma=gamma,
        initial_infected=initial_infected,
        max_steps=max_steps,
        seed=seed,
        network_type="watts_strogatz",
        network_params={"k": 4, "p": 0.15},
    )
    return EpidemicSimulation(cfg, g).run()


class TestComputeMetrics:
    def test_basic_fields(self):
        result = _run()
        m = compute_metrics(result)
        assert isinstance(m, EpidemicMetrics)
        assert m.n == 40
        assert m.total_infected >= 0
        assert m.peak_infected >= 0
        assert 0.0 <= m.attack_rate <= 1.0
        assert 0.0 <= m.final_infection_proportion <= 1.0
        assert 0.0 <= m.max_infection_proportion <= 1.0
        assert m.final_S + m.final_I + m.final_R == m.n

    def test_no_infection_case(self):
        result = _run(initial_infected=0, beta=0.9)
        m = compute_metrics(result)
        assert m.total_infected == 0
        assert m.peak_infected == 0
        assert m.time_to_peak is None
        assert m.epidemic_duration is None
        assert m.attack_rate == 0.0
        assert m.had_epidemic is False
        assert m.final_S == m.n
        assert m.final_I == 0
        assert m.final_R == 0

    def test_beta_zero_metrics(self):
        result = _run(beta=0.0, initial_infected=3)
        m = compute_metrics(result)
        assert m.total_infected == 3
        assert m.peak_infected == 3
        assert m.attack_rate == pytest.approx(3 / 40)

    def test_peak_consistency(self):
        result = _run()
        m = compute_metrics(result)
        assert m.peak_infected == int(result.history["I"].max())
        if m.peak_infected > 0:
            assert m.time_to_peak is not None
            assert m.max_infection_proportion == pytest.approx(m.peak_infected / m.n)

    def test_attack_rate_equals_final_prop(self):
        result = _run()
        m = compute_metrics(result)
        assert m.attack_rate == m.final_infection_proportion

    def test_empty_history(self):
        cfg = SimulationConfig(n=10)
        empty = SimulationResult(
            history=pd.DataFrame(columns=["time", "S", "I", "R"]),
            config=cfg,
            final_states={},
            infection_times={},
            recovery_times={},
        )
        m = compute_metrics(empty)
        assert m.total_infected == 0
        assert m.n == 10


class TestAggregateHistories:
    def test_aggregation_shape(self):
        histories = [_run(seed=s).history for s in range(5)]
        agg = aggregate_histories(histories)
        assert "S_mean" in agg.columns
        assert "I_mean" in agg.columns
        assert "R_mean" in agg.columns
        assert "I_ci_low" in agg.columns
        assert agg["n_runs"].iloc[0] == 5

    def test_mean_within_bounds(self):
        histories = [_run(seed=s, n=30).history for s in range(3)]
        agg = aggregate_histories(histories)
        assert (agg["S_mean"] >= 0).all()
        assert (agg["I_mean"] >= 0).all()
        assert (agg["R_mean"] >= 0).all()

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            aggregate_histories([])


class TestExperimentRunner:
    def test_repeated_runs(self):
        runner = ExperimentRunner(base_seed=10)
        cfg = SimulationConfig(
            n=25,
            beta=0.3,
            gamma=0.15,
            initial_infected=1,
            max_steps=40,
            seed=10,
            network_type="erdos_renyi",
            network_params={"p": 0.15},
        )
        exp = runner.run_repeated(cfg, n_repetitions=3)
        assert exp.n_repetitions == 3
        assert len(exp.raw_results) == 3
        assert len(exp.metrics_per_run) == 3
        assert "attack_rate" in exp.mean_metrics
        assert not exp.aggregated_history.empty

    def test_reproducibility_of_repeated(self):
        runner = ExperimentRunner(base_seed=99)
        cfg = SimulationConfig(
            n=20,
            beta=0.35,
            gamma=0.1,
            initial_infected=1,
            max_steps=30,
            seed=99,
            network_type="barabasi_albert",
            network_params={"m": 2},
        )
        exp1 = runner.run_repeated(cfg, n_repetitions=2)
        exp2 = runner.run_repeated(cfg, n_repetitions=2)
        assert list(exp1.raw_results[0].history["I"]) == list(
            exp2.raw_results[0].history["I"]
        )

    def test_compare_networks(self):
        runner = ExperimentRunner(base_seed=5)
        comparison = runner.compare_networks(
            n=30,
            beta=0.3,
            gamma=0.1,
            n_repetitions=2,
            max_steps=40,
            seed=5,
        )
        assert len(comparison) == 3
        for exp in comparison.values():
            assert exp.n_repetitions == 2


