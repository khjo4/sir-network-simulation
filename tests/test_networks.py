"""Tests for network generation and statistics."""

import pytest
import networkx as nx

from src.network import (
    NetworkGenerator,
    NetworkType,
    NetworkStats,
)


class TestErdosRenyi:
    def test_correct_size(self):
        g = NetworkGenerator.generate_erdos_renyi(50, 0.1, seed=1)
        assert g.number_of_nodes() == 50

    def test_invalid_p(self):
        with pytest.raises(ValueError):
            NetworkGenerator.generate_erdos_renyi(10, 1.5)

    def test_invalid_n(self):
        with pytest.raises(ValueError):
            NetworkGenerator.generate_erdos_renyi(0, 0.1)


class TestWattsStrogatz:
    def test_correct_size(self):
        g = NetworkGenerator.generate_watts_strogatz(40, 4, 0.1, seed=2)
        assert g.number_of_nodes() == 40

    def test_k_must_be_even(self):
        with pytest.raises(ValueError):
            NetworkGenerator.generate_watts_strogatz(20, 3, 0.1)

    def test_k_out_of_range(self):
        with pytest.raises(ValueError):
            NetworkGenerator.generate_watts_strogatz(10, 10, 0.1)


class TestBarabasiAlbert:
    def test_correct_size(self):
        g = NetworkGenerator.generate_barabasi_albert(60, 2, seed=3)
        assert g.number_of_nodes() == 60

    def test_invalid_m(self):
        with pytest.raises(ValueError):
            NetworkGenerator.generate_barabasi_albert(10, 0)
        with pytest.raises(ValueError):
            NetworkGenerator.generate_barabasi_albert(10, 10)


class TestUnifiedGenerate:
    def test_all_types(self):
        for nt in NetworkType:
            g, params = NetworkGenerator.generate(nt, 30, seed=0, p=0.1, k=4, m=2)
            assert g.number_of_nodes() == 30
            assert "n" in params

    def test_from_string(self):
        assert NetworkType.from_string("ER") == NetworkType.ERDOS_RENYI
        assert NetworkType.from_string("small_world") == NetworkType.WATTS_STROGATZ
        assert NetworkType.from_string("scale-free") == NetworkType.BARABASI_ALBERT


class TestComparableParameters:
    def test_produces_similar_degrees(self):
        n = 100
        target = 4.0
        params = NetworkGenerator.comparable_parameters(n, target)
        degrees = []
        for nt, p in params.items():
            g, _ = NetworkGenerator.generate(nt, n, seed=7, **{k: v for k, v in p.items() if k != "n"})
            avg = sum(d for _, d in g.degree()) / n
            degrees.append(avg)
        # All within a reasonable band of the target
        for d in degrees:
            assert abs(d - target) < 2.0


class TestNetworkStats:
    def test_connected_graph_has_path_length(self):
        g = nx.path_graph(10)
        stats = NetworkGenerator.compute_stats(g, network_type="path")
        assert stats.is_connected
        assert stats.n_nodes == 10
        assert stats.average_shortest_path is not None
        assert stats.n_components == 1

    def test_disconnected_graph_handled(self):
        g = nx.Graph()
        g.add_nodes_from(range(10))
        g.add_edges_from([(0, 1), (1, 2), (5, 6)])  # two components + isolates
        stats = NetworkGenerator.compute_stats(g)
        assert not stats.is_connected
        assert stats.n_components >= 2
        # Path length computed on largest CC only
        assert stats.average_shortest_path is not None or stats.largest_component_size < 2
        assert stats.largest_component_size == 3

    def test_empty_graph(self):
        g = nx.Graph()
        stats = NetworkGenerator.compute_stats(g)
        assert stats.n_nodes == 0
        assert stats.average_shortest_path is None

    def test_density_and_clustering(self):
        g = nx.complete_graph(5)
        stats = NetworkGenerator.compute_stats(g)
        assert stats.density == pytest.approx(1.0)
        assert stats.average_clustering == pytest.approx(1.0)

    def test_to_dict(self):
        g = nx.cycle_graph(6)
        stats = NetworkGenerator.compute_stats(g, "cycle", {"n": 6})
        d = stats.to_dict()
        assert d["n_nodes"] == 6
        assert isinstance(d["degree_distribution"], dict)

    def test_validate_graph_size(self):
        g = nx.erdos_renyi_graph(25, 0.2, seed=1)
        assert NetworkGenerator.validate_graph_size(g, 25)
        assert not NetworkGenerator.validate_graph_size(g, 24)


