"""Tests for the epidemic simulation engine."""

import pytest
import networkx as nx
import numpy as np

from src.agent import HealthState
from src.epidemic import (
    EpidemicSimulation,
    SimulationConfig,
)
from src.network import NetworkGenerator


def _make_sim(
    n: int = 30,
    beta: float = 0.3,
    gamma: float = 0.1,
    initial_infected: int = 1,
    max_steps: int = 50,
    seed: int = 42,
    network_type: str = "watts_strogatz",
    **net_kwargs,
) -> EpidemicSimulation:
    defaults = {"k": 4, "p": 0.1, "m": 2}
    defaults.update(net_kwargs)
    g, _ = NetworkGenerator.generate(network_type, n, seed=seed, **defaults)
    cfg = SimulationConfig(
        n=n,
        beta=beta,
        gamma=gamma,
        initial_infected=initial_infected,
        max_steps=max_steps,
        seed=seed,
        network_type=network_type,
        network_params={k: v for k, v in defaults.items() if k in ("k", "p", "m")},
    )
    return EpidemicSimulation(cfg, g)


class TestInfectionProbability:
    def test_zero_neighbors(self):
        assert EpidemicSimulation.infection_probability(0.5, 0) == 0.0

    def test_beta_zero(self):
        assert EpidemicSimulation.infection_probability(0.0, 5) == 0.0

    def test_beta_one(self):
        assert EpidemicSimulation.infection_probability(1.0, 1) == 1.0
        assert EpidemicSimulation.infection_probability(1.0, 3) == 1.0

    def test_formula(self):
        beta, k = 0.2, 3
        expected = 1 - (1 - beta) ** k
        assert EpidemicSimulation.infection_probability(beta, k) == pytest.approx(expected)

    def test_invalid_inputs(self):
        with pytest.raises(ValueError):
            EpidemicSimulation.infection_probability(-0.1, 1)
        with pytest.raises(ValueError):
            EpidemicSimulation.infection_probability(0.5, -1)


class TestConfigValidation:
    def test_valid_config(self):
        cfg = SimulationConfig(n=10, beta=0.2, gamma=0.1)
        cfg.validate()  # should not raise

    def test_invalid_beta(self):
        with pytest.raises(ValueError):
            SimulationConfig(n=10, beta=1.5).validate()

    def test_initial_infected_exceeds_n(self):
        with pytest.raises(ValueError):
            SimulationConfig(n=5, initial_infected=10).validate()


class TestPopulationConservation:
    def test_s_plus_i_plus_r_equals_n(self):
        sim = _make_sim(n=40, seed=7)
        result = sim.run()
        assert result.population_check()
        for _, row in result.history.iterrows():#التحقق من أن S + I + R = N في كل لقطة.
            assert row["S"] + row["I"] + row["R"] == 40
            assert row["S"] >= 0 and row["I"] >= 0 and row["R"] >= 0


class TestBetaZero:
    def test_no_new_infections(self):
        sim = _make_sim(n=40, beta=0.0, gamma=0.1, initial_infected=3, seed=1)
        result = sim.run()
        # Only the initially infected can ever be infected
        total_ever = 40 - int(result.history.iloc[-1]["S"])
        assert total_ever == 3
        # new_infections after t=0 should all be 0
        later = result.history[result.history["time"] > 0]
        assert later["new_infections"].sum() == 0


class TestGammaOne:
    def test_initial_infectees_recover_at_step_one(self):
        """
        With γ = 1, agents infected at the *beginning* of a step recover
        by the end of that step.  Newly infected agents do NOT recover
        in the same step.
        """
        # Use a complete graph so infection spreads, but focus on recovery
        g = nx.complete_graph(10)
        cfg = SimulationConfig(
            n=10, beta=0.0, gamma=1.0, initial_infected=2, max_steps=5, seed=0
        )
        sim = EpidemicSimulation(cfg, g)
        sim.seed_infection(n_infected=2)
        assert sim.count_infected() == 2

        sim.step()  # γ=1 → both initial infectees recover
        assert sim.count_infected() == 0
        assert sim.count_recovered() == 2


class TestNoInitialInfected:
    def test_no_epidemic(self):
        sim = _make_sim(n=30, beta=0.9, gamma=0.05, initial_infected=0, seed=5)
        result = sim.run()
        assert result.history["I"].sum() == 0
        assert int(result.history.iloc[-1]["S"]) == 30
        assert int(result.history.iloc[-1]["R"]) == 0


class TestNewlyInfectedCannotRecoverSameStep:
    def test_same_step_protection(self):
        """
        Force a scenario: one infected connected to one susceptible,
        β=1, γ=1.  At step 1 the susceptible becomes infected and must
        NOT recover in that same step.
        """
        g = nx.path_graph(2)  # 0—1
        cfg = SimulationConfig(
            n=2, beta=1.0, gamma=1.0, initial_infected=1, max_steps=3, seed=0
        )
        sim = EpidemicSimulation(cfg, g)
        sim.seed_infection(specific_ids=[0])
        assert sim.agents[0].is_infected()
        assert sim.agents[1].is_susceptible()

        sim.step()
        # Agent 0 (was infected) recovers (γ=1)
        # Agent 1 (newly infected) stays infected
        assert sim.agents[0].is_recovered()
        assert sim.agents[1].is_infected()
        assert sim.agents[1].infection_time == 1


class TestRecoveredCannotBeReinfected:
    def test_recovered_stay_recovered(self):
        g = nx.complete_graph(5)
        cfg = SimulationConfig(
            n=5, beta=1.0, gamma=1.0, initial_infected=1, max_steps=20, seed=3
        )
        sim = EpidemicSimulation(cfg, g)
        result = sim.run()
        # Anyone who recovered must still be R
        for aid, state in result.final_states.items():
            if result.recovery_times[aid] is not None:
                assert state == "R"


class TestReproducibility:
    def test_same_seed_same_result(self):
        sim1 = _make_sim(n=35, beta=0.25, gamma=0.1, seed=99)
        sim2 = _make_sim(n=35, beta=0.25, gamma=0.1, seed=99)
        r1 = sim1.run()
        r2 = sim2.run()
        assert list(r1.history["I"]) == list(r2.history["I"])
        assert list(r1.history["S"]) == list(r2.history["S"])
        assert list(r1.history["R"]) == list(r2.history["R"])

    def test_different_seeds_differ(self):
        sim1 = _make_sim(n=50, beta=0.4, gamma=0.1, seed=1, max_steps=40)
        sim2 = _make_sim(n=50, beta=0.4, gamma=0.1, seed=2, max_steps=40)
        r1 = sim1.run()
        r2 = sim2.run()
        # Extremely unlikely to be identical with different seeds
        assert list(r1.history["I"]) != list(r2.history["I"]) or list(
            r1.history["S"]
        ) != list(r2.history["S"])


class TestProportions:
    def test_proportions_in_unit_interval(self):
        sim = _make_sim(n=40, seed=11)
        result = sim.run()
        n = 40
        for _, row in result.history.iterrows():
            for col in ("S", "I", "R"):
                prop = row[col] / n
                assert 0.0 <= prop <= 1.0


class TestDisconnectedNetwork:
    def test_simulation_on_disconnected_graph(self):
        g = nx.Graph()
        g.add_nodes_from(range(20))
        g.add_edges_from([(i, i + 1) for i in range(9)])  # component 0-9
        g.add_edges_from([(i, i + 1) for i in range(10, 19)])  # component 10-19
        cfg = SimulationConfig(
            n=20, beta=0.5, gamma=0.1, initial_infected=1, max_steps=30, seed=4
        )
        sim = EpidemicSimulation(cfg, g)
        # Seed infection in first component
        sim.seed_infection(specific_ids=[0])
        result = sim.run()
        assert result.population_check()
        # Second component should remain fully susceptible
        for aid in range(10, 20):
            assert result.final_states[aid] == "S"


