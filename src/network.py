"""توليد الشبكات الاجتماعية: عشوائية، عالم صغير، وخالية من المقياس."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np


class NetworkType(Enum):
    """أنواع الشبكات الاجتماعية المدعومة."""

    ERDOS_RENYI = "erdos_renyi"
    WATTS_STROGATZ = "watts_strogatz"
    BARABASI_ALBERT = "barabasi_albert"

    @classmethod
    def from_string(cls, value: str) -> "NetworkType":
        """Parse a string into a NetworkType (case-insensitive)."""
        normalised = value.strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "er": cls.ERDOS_RENYI,
            "random": cls.ERDOS_RENYI,
            "erdos_renyi": cls.ERDOS_RENYI,
            "ws": cls.WATTS_STROGATZ,
            "small_world": cls.WATTS_STROGATZ,
            "watts_strogatz": cls.WATTS_STROGATZ,
            "ba": cls.BARABASI_ALBERT,
            "scale_free": cls.BARABASI_ALBERT,
            "barabasi_albert": cls.BARABASI_ALBERT,
        }
        if normalised not in aliases:
            raise ValueError(
                f"Unknown network type '{value}'. "
                f"Choose from: {[e.value for e in cls]}"
            )
        return aliases[normalised]


@dataclass
class NetworkStats:
    """
    إحصائيات الشبكة (Network Statistics).

    Average shortest path length is computed only on the largest
    connected component when the graph is disconnected.
    """

    n_nodes: int
    n_edges: int
    average_degree: float
    average_clustering: float
    average_shortest_path: Optional[float]
    density: float
    is_connected: bool
    n_components: int
    largest_component_size: int
    degree_distribution: Dict[int, int]
    network_type: str
    parameters: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dictionary (JSON / CSV friendly)."""
        d = asdict(self)
        # degree_distribution keys are ints — fine for JSON via str
        d["degree_distribution"] = {
            str(k): v for k, v in self.degree_distribution.items()
        }
        return d


class NetworkGenerator:
    """
    Factory for generating social-network graphs and computing statistics.

    Designed so that the three topologies can be built with approximately
    comparable average node degrees for fair epidemic comparisons.
    """

    # ------------------------------------------------------------------
    # Generators
    # ------------------------------------------------------------------

    @staticmethod
    def generate_erdos_renyi(
        n: int,
        p: float,
        seed: Optional[int] = None,
    ) -> nx.Graph:
        """
        Erdős–Rényi random graph G(n, p).

        Parameters
        ----------
        n : int
            Number of nodes (must be ≥ 1).
        p : float
            Edge probability in [0, 1].
        seed : int, optional
            Random seed for reproducibility.
        """
        NetworkGenerator._validate_n(n)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"Edge probability p must be in [0, 1], got {p}")
        return nx.erdos_renyi_graph(n, p, seed=seed)

    @staticmethod
    def generate_watts_strogatz(
        n: int,
        k: int,
        p: float,
        seed: Optional[int] = None,
    ) -> nx.Graph:
        """
        Watts–Strogatz small-world graph.

        Parameters
        ----------
        n : int
            Number of nodes (must be > k).
        k : int
            Each node is joined to its *k* nearest neighbours.
            Must be even and satisfy 0 ≤ k < n.
        p : float
            Rewiring probability in [0, 1].
        seed : int, optional
            Random seed.
        """
        NetworkGenerator._validate_n(n)
        if k < 0 or k >= n:
            raise ValueError(f"k must satisfy 0 ≤ k < n; got k={k}, n={n}")
        if k % 2 != 0:
            raise ValueError(f"k must be even for Watts–Strogatz; got k={k}")
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"Rewiring probability p must be in [0, 1], got {p}")
        return nx.watts_strogatz_graph(n, k, p, seed=seed)

    @staticmethod
    def generate_barabasi_albert(
        n: int,
        m: int,
        seed: Optional[int] = None,
    ) -> nx.Graph:
        """
        Barabási–Albert preferential-attachment (scale-free) graph.

        Parameters
        ----------
        n : int
            Number of nodes (must be ≥ m).
        m : int
            Number of edges to attach from a new node to existing nodes
            (1 ≤ m < n).
        seed : int, optional
            Random seed.
        """
        NetworkGenerator._validate_n(n)
        if m < 1 or m >= n:
            raise ValueError(f"m must satisfy 1 ≤ m < n; got m={m}, n={n}")
        return nx.barabasi_albert_graph(n, m, seed=seed)

    # ------------------------------------------------------------------
    # Unified entry point
    # ------------------------------------------------------------------

    @staticmethod
    def generate(
        network_type: NetworkType | str,
        n: int,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Tuple[nx.Graph, Dict[str, Any]]:
        """
        Generate a network of the requested type.

        Returns
        -------
        graph : nx.Graph
        params : dict
            The parameters actually used (useful for metadata export).
        """
        if isinstance(network_type, str):
            network_type = NetworkType.from_string(network_type)

        if network_type == NetworkType.ERDOS_RENYI:
            p = float(kwargs.get("p", 0.05))
            g = NetworkGenerator.generate_erdos_renyi(n, p, seed=seed)
            params: Dict[str, Any] = {"n": n, "p": p, "seed": seed}

        elif network_type == NetworkType.WATTS_STROGATZ:
            k = int(kwargs.get("k", 4))
            # ensure k is even
            if k % 2 != 0:
                k = k - 1 if k > 0 else 0
            p = float(kwargs.get("p", 0.1))
            g = NetworkGenerator.generate_watts_strogatz(n, k, p, seed=seed)
            params = {"n": n, "k": k, "p": p, "seed": seed}

        elif network_type == NetworkType.BARABASI_ALBERT:
            m = int(kwargs.get("m", 2))
            g = NetworkGenerator.generate_barabasi_albert(n, m, seed=seed)
            params = {"n": n, "m": m, "seed": seed}

        else:
            raise ValueError(f"Unsupported network type: {network_type}")

        return g, params

    # ------------------------------------------------------------------
    # Fair-comparison helpers
    # ------------------------------------------------------------------

    @staticmethod
    def comparable_parameters( #بتحوّل الدرجة المستهدفة لـ p و k و m حتى تكون المقارنة عادلة.
        n: int,
        target_avg_degree: float = 4.0,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Derive parameters that yield approximately the same average
        degree across the three network models.

        For ER:   ⟨k⟩ ≈ p · (n − 1)  ⇒  p = ⟨k⟩ / (n − 1)
        For WS:   ⟨k⟩ = k            ⇒  k = round_even(⟨k⟩)
        For BA:   ⟨k⟩ ≈ 2m           ⇒  m = round(⟨k⟩ / 2)

        Returns a dict keyed by NetworkType.value.
        """
        if n < 3:
            raise ValueError("n must be ≥ 3 for comparable networks")
        if target_avg_degree <= 0:
            raise ValueError("target_avg_degree must be positive")

        # ER
        p_er = min(1.0, target_avg_degree / max(n - 1, 1))

        # WS — k must be even and < n
        k_ws = int(round(target_avg_degree))
        if k_ws % 2 != 0:
            k_ws += 1
        k_ws = max(2, min(k_ws, n - 1 if (n - 1) % 2 == 0 else n - 2))

        # BA
        m_ba = max(1, min(int(round(target_avg_degree / 2)), n - 1))

        return {
            NetworkType.ERDOS_RENYI.value: {"n": n, "p": p_er},
            NetworkType.WATTS_STROGATZ.value: {"n": n, "k": k_ws, "p": 0.1},
            NetworkType.BARABASI_ALBERT.value: {"n": n, "m": m_ba},
        }

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    @staticmethod
    def compute_stats(
        graph: nx.Graph,
        network_type: str = "",
        parameters: Optional[Dict[str, Any]] = None,
    ) -> NetworkStats:
        """
        Compute descriptive network statistics.

        Average shortest path length is calculated on the *largest
        connected component* when the graph is disconnected, and set
        to None for empty / single-node graphs.
        """
        n_nodes = graph.number_of_nodes()
        n_edges = graph.number_of_edges()

        degrees = [d for _, d in graph.degree()]
        avg_degree = float(np.mean(degrees)) if degrees else 0.0

        avg_clustering = (
            float(nx.average_clustering(graph)) if n_nodes > 0 else 0.0
        )
        density = float(nx.density(graph)) if n_nodes > 1 else 0.0

        # Connected components
        if n_nodes == 0:
            is_connected = True
            n_components = 0
            largest_cc_size = 0
            avg_path: Optional[float] = None
        else:
            components = list(nx.connected_components(graph))
            n_components = len(components)
            is_connected = n_components == 1
            largest_cc = max(components, key=len)
            largest_cc_size = len(largest_cc)

            if largest_cc_size >= 2:
                subgraph = graph.subgraph(largest_cc)
                avg_path = float(nx.average_shortest_path_length(subgraph))
            else:
                avg_path = None

        # Degree distribution
        deg_dist: Dict[int, int] = {}
        for d in degrees:
            deg_dist[d] = deg_dist.get(d, 0) + 1

        return NetworkStats(
            n_nodes=n_nodes,
            n_edges=n_edges,
            average_degree=avg_degree,
            average_clustering=avg_clustering,
            average_shortest_path=avg_path,
            density=density,
            is_connected=is_connected,
            n_components=n_components,
            largest_component_size=largest_cc_size,
            degree_distribution=dict(sorted(deg_dist.items())),
            network_type=network_type,
            parameters=parameters or {},
        )

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_n(n: int) -> None:
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"Number of nodes n must be a positive integer, got {n}")

    @staticmethod
    def validate_graph_size(graph: nx.Graph, expected_n: int) -> bool:
        """Return True if the graph has exactly *expected_n* nodes."""
        return graph.number_of_nodes() == expected_n
