"""محرك المحاكاة: SIR بخطوات زمنية وتحديث متزامن على الشبكة."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from .agent import Agent, HealthState


@dataclass
class SimulationConfig: #الإعدادات اللي بتختاريها، متل β و γ والدرجة المستهدفة.تجمع ثم يتم تشغيل الدالة validate
    """
    إعدادات المحاكاة (Simulation Configuration).

    Attributes
    ----------
    n : int
        Population size (number of agents / nodes).
    beta : float
        Per-neighbour transmission probability per time step.
    gamma : float
        Recovery probability per time step.
    initial_infected : int
        Number of initially infected agents.
    max_steps : int
        Maximum simulation duration (time steps).
    seed : Optional[int]
        Random seed for reproducibility.
    network_type : str
        Network model identifier.
    network_params : dict
        Extra parameters forwarded to the network generator.
    """

    n: int = 100
    beta: float = 0.3
    gamma: float = 0.1
    initial_infected: int = 1
    max_steps: int = 100
    seed: Optional[int] = 42
    network_type: str = "watts_strogatz"
    network_params: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:#التحقق من الإعدادات الصحيحة.
        """Raise ValueError if any parameter is invalid."""
        if self.n < 1:
            raise ValueError(f"Population n must be ≥ 1, got {self.n}")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {self.beta}")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if self.initial_infected < 0:
            raise ValueError("initial_infected must be ≥ 0")
        if self.initial_infected > self.n:
            raise ValueError(
                f"initial_infected ({self.initial_infected}) cannot exceed n ({self.n})"
            )
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be ≥ 1, got {self.max_steps}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SimulationResult:
    """
    نتائج محاكاة واحدة (Single-run Simulation Result).

    Attributes
    ----------
    history : pd.DataFrame
        Columns: time, S, I, R, new_infections, new_recoveries.
    config : SimulationConfig
        Configuration used for this run.
    final_states : Dict[int, str]
        Final health state of every agent (id → state value).
    infection_times : Dict[int, Optional[int]]
        Infection time of every agent.
    recovery_times : Dict[int, Optional[int]]
        Recovery time of every agent.
    """

    history: pd.DataFrame
    config: SimulationConfig
    final_states: Dict[int, str]
    infection_times: Dict[int, Optional[int]]
    recovery_times: Dict[int, Optional[int]]
    network_stats: Optional[Dict[str, Any]] = None
    graph: Any = None

    @property
    def n(self) -> int:
        return self.config.n

    def population_check(self) -> bool:
        """Verify S + I + R = N at every recorded time step."""
        totals = self.history["S"] + self.history["I"] + self.history["R"]
        return bool(np.all(totals == self.n))

    def reached_step_limit(self) -> bool:
        """True when the run hit ``max_steps`` while infected agents remain.

        The attack rate and the final infected proportion are then lower
        bounds: susceptible neighbours could still have been infected if
        the simulation had continued.
        """
        if self.history is None or self.history.empty:
            return False
        final_i = int(self.history.iloc[-1]["I"])
        if final_i <= 0:
            return False
        final_t = int(self.history.iloc[-1]["time"])
        return final_t >= int(self.config.max_steps)


class EpidemicSimulation:
    """
    Discrete-time Agent-Based SIR epidemic simulator on a NetworkX graph.

    Usage
    -----
    >>> sim = EpidemicSimulation(config, graph)
    >>> result = sim.run()
    """

    def __init__(
        self,
        config: SimulationConfig,
        graph: nx.Graph,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        config.validate()
        if graph.number_of_nodes() != config.n:
            raise ValueError(
                f"Graph has {graph.number_of_nodes()} nodes but config.n={config.n}"
            )

        self.config = config
        self.graph = graph
        self.rng = rng if rng is not None else np.random.default_rng(config.seed)

        # Build agents from graph
        self.agents: Dict[int, Agent] = {}
        for node_id in graph.nodes():
            agent = Agent(agent_id=int(node_id))
            neighbors = [int(nb) for nb in graph.neighbors(node_id)]
            agent.set_neighbors(neighbors)
            self.agents[agent.agent_id] = agent

        self._time: int = 0
        self._history: List[Dict[str, Any]] = []
        self._seeded_initial: bool = False

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    #اختيار المصابين الأوائل عشوائياً.
    def seed_infection(
        self,
        n_infected: Optional[int] = None,
        specific_ids: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """
        Infect the initial set of agents at time t = 0.

        Parameters
        ----------
        n_infected : int, optional
            Number of randomly chosen initial infectees.
            Defaults to config.initial_infected.
        specific_ids : sequence of int, optional
            Explicit agent IDs to infect (overrides random selection).

        Returns
        -------
        list of int
            IDs of the initially infected agents.
        """
        if specific_ids is not None:
            ids = list(specific_ids)
            for aid in ids:
                if aid not in self.agents:
                    raise ValueError(f"Agent id {aid} not in population")
                self.agents[aid].infect(time_step=0)
        else:
            count = n_infected if n_infected is not None else self.config.initial_infected
            if count < 0 or count > self.config.n:
                raise ValueError(f"n_infected must be in [0, {self.config.n}]")
            all_ids = list(self.agents.keys())
            chosen = self.rng.choice(all_ids, size=count, replace=False) if count > 0 else []
            ids = [int(i) for i in chosen]
            for aid in ids:
                self.agents[aid].infect(time_step=0)

        self._seeded_initial = True
        self._record(new_infections=len(ids), new_recoveries=0)
        return ids

    # ------------------------------------------------------------------
    # Infection probability (pure function — also tested independently)
    # ------------------------------------------------------------------
    #المعادلة اللي بتحسب احتمال العدوى.
    @staticmethod
    def infection_probability(beta: float, k_infected_neighbors: int) -> float:
        """
        P(infection) = 1 − (1 − β)^k

        Parameters
        ----------
        beta : float
            Per-neighbour transmission probability.
        k_infected_neighbors : int
            Number of infected neighbours.
        """
        if k_infected_neighbors < 0:
            raise ValueError("k_infected_neighbors must be ≥ 0")
        if not 0.0 <= beta <= 1.0:
            raise ValueError("beta must be in [0, 1]")
        if k_infected_neighbors == 0 or beta == 0.0:
            return 0.0
        if beta == 1.0:
            return 1.0
        return 1.0 - (1.0 - beta) ** k_infected_neighbors

    # ------------------------------------------------------------------
    # Single time-step
    # ------------------------------------------------------------------
    #خطوة زمنية كاملة، بتاخد اللقطة وبتطبّق العدوى والتعافي والتحديث المتزامن.
    def step(self) -> Dict[str, Any]:
        """
        Execute one synchronous time step.

        Algorithm
        ---------
        1. Snapshot current states.
        2. For each Susceptible: compute P_i, draw Bernoulli → mark for infection.
        3. For each Infected (who was already I at step start): draw recovery.
           Newly infected agents are excluded from recovery this step.
        4. Apply all transitions synchronously.
        5. Record population counts.
        """
        if not self._seeded_initial:
            self.seed_infection()

        self._time += 1
        beta = self.config.beta
        gamma = self.config.gamma

        # --- Phase 1: snapshot ---
        currently_infected: List[int] = [
            aid for aid, a in self.agents.items() if a.is_infected()
        ]
        currently_susceptible: List[int] = [
            aid for aid, a in self.agents.items() if a.is_susceptible()
        ]

        to_infect: List[int] = []
        to_recover: List[int] = []

        # --- Phase 2: infection trials ---
        infected_set = set(currently_infected)
        for sid in currently_susceptible:
            agent = self.agents[sid]
            k = sum(1 for nb in agent.neighbors if nb in infected_set)
            p_inf = self.infection_probability(beta, k)
            if p_inf > 0.0 and self.rng.random() < p_inf:
                to_infect.append(sid)

        # --- Phase 3: recovery trials (only pre-existing infectees) ---
        for iid in currently_infected:
            if self.rng.random() < gamma:
                to_recover.append(iid)

        # --- Phase 4: synchronous updates ---
        for sid in to_infect:
            self.agents[sid].infect(time_step=self._time)
        for iid in to_recover:
            self.agents[iid].recover(time_step=self._time)

        # --- Phase 5: record ---
        record = self._record(
            new_infections=len(to_infect),
            new_recoveries=len(to_recover),
        )
        return record

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------
    # الحلقة اللي بتوقف لما I = 0 أو لما توصل للحد الأقصى.
    def run(
        self,
        max_steps: Optional[int] = None,
        early_stop: bool = True,
    ) -> SimulationResult:
        """
        Run the full simulation.

        Parameters
        ----------
        max_steps : int, optional
            Override config.max_steps.
        early_stop : bool
            Stop early when no infected agents remain.

        Returns
        -------
        SimulationResult
        """
        if not self._seeded_initial:
            self.seed_infection()

        steps = max_steps if max_steps is not None else self.config.max_steps

        for _ in range(steps):
            self.step()
            if early_stop and self.count_infected() == 0:
                break

        return self.get_result()

    def reset(self, new_seed: Optional[int] = None) -> None:
        """Reset all agents and history; optionally set a new RNG seed."""
        for agent in self.agents.values():
            agent.reset()
        self._time = 0
        self._history = []
        self._seeded_initial = False
        if new_seed is not None:
            self.rng = np.random.default_rng(new_seed)
        elif self.config.seed is not None:
            self.rng = np.random.default_rng(self.config.seed)

    # ------------------------------------------------------------------
    # Counters
    # ------------------------------------------------------------------

    def count_susceptible(self) -> int:
        return sum(1 for a in self.agents.values() if a.is_susceptible())

    def count_infected(self) -> int:
        return sum(1 for a in self.agents.values() if a.is_infected())

    def count_recovered(self) -> int:
        return sum(1 for a in self.agents.values() if a.is_recovered())

    def population_counts(self) -> Tuple[int, int, int]:
        """Return (S, I, R)."""
        s = i = r = 0
        for a in self.agents.values():
            if a.state == HealthState.S:
                s += 1
            elif a.state == HealthState.I:
                i += 1
            else:
                r += 1
        return s, i, r

    # ------------------------------------------------------------------
    # Recording / export
    # ------------------------------------------------------------------

    def _record(self, new_infections: int, new_recoveries: int) -> Dict[str, Any]:
        s, i, r = self.population_counts()
        record = {
            "time": self._time,
            "S": s,
            "I": i,
            "R": r,
            "new_infections": new_infections,
            "new_recoveries": new_recoveries,
        }
        self._history.append(record)
        return record

    def get_history_df(self) -> pd.DataFrame:
        """Return the time-series history as a DataFrame."""
        return pd.DataFrame(self._history)

    def get_result(self) -> SimulationResult:
        """Package the current simulation state into a SimulationResult."""
        return SimulationResult(
            history=self.get_history_df(),
            config=self.config,
            final_states={aid: a.state.value for aid, a in self.agents.items()},
            infection_times={aid: a.infection_time for aid, a in self.agents.items()},
            recovery_times={aid: a.recovery_time for aid, a in self.agents.items()},
            graph=self.graph,
        )

    def get_agent_states_for_plot(self) -> Dict[int, str]:
        """Return {agent_id: state_value} for network colouring."""
        return {aid: a.state.value for aid, a in self.agents.items()}
