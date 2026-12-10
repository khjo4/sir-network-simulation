"""الوكيل: فرد مستقل في الشبكة بحالة صحية وجيران محليين."""
#صنف الوكيل، يعني حالاته S و I و R، وجيرانه،
from __future__ import annotations

from enum import Enum
from typing import List, Optional, Set


class HealthState(Enum):
    """حالات الصحة (SIR Health States)."""

    S = "S"  # Susceptible — قابل للإصابة
    I = "I"  # Infected — مصاب
    R = "R"  # Recovered — متعافٍ


class Agent:
    """
    Independent individual agent in the epidemic ABM.

    Attributes
    ----------
    agent_id : int
        Unique identifier.
    state : HealthState
        Current health condition (S / I / R).
    neighbors : List[int]
        IDs of neighboring agents in the social network.
    infection_time : Optional[int]
        Time step when infection occurred (None if never infected).
    recovery_time : Optional[int]
        Time step when recovery occurred (None if never recovered).
    infection_duration : Optional[int]
        Number of time steps spent infected.
    """

    __slots__ = (
        "agent_id",
        "state",
        "neighbors",
        "infection_time",
        "recovery_time",
        "infection_duration",
    )

    def __init__(self, agent_id: int, state: HealthState = HealthState.S) -> None:
        if agent_id < 0:
            raise ValueError(f"agent_id must be non-negative, got {agent_id}")
        self.agent_id: int = agent_id
        self.state: HealthState = state
        self.neighbors: List[int] = []
        self.infection_time: Optional[int] = None
        self.recovery_time: Optional[int] = None
        self.infection_duration: Optional[int] = None

    # ------------------------------------------------------------------
    # State queries
    # ------------------------------------------------------------------

    def is_susceptible(self) -> bool:
        """Return True if the agent is Susceptible."""
        return self.state == HealthState.S

    def is_infected(self) -> bool:
        """Return True if the agent is Infected."""
        return self.state == HealthState.I

    def is_recovered(self) -> bool:
        """Return True if the agent is Recovered."""
        return self.state == HealthState.R

    # ------------------------------------------------------------------
    # Neighbourhood
    # ------------------------------------------------------------------

    def set_neighbors(self, neighbor_ids: List[int]) -> None:
        """
        Assign neighbour IDs from the social network.

        Self-loops are rejected. Duplicate IDs are removed while
        preserving encounter order.
        """
        seen: Set[int] = set()
        cleaned: List[int] = []
        for nid in neighbor_ids:
            if nid == self.agent_id:
                continue  # agents must not infect themselves
            if nid not in seen:
                seen.add(nid)
                cleaned.append(nid)
        self.neighbors = cleaned

    def degree(self) -> int:
        """Return the number of neighbours (node degree)."""
        return len(self.neighbors)

    # ------------------------------------------------------------------
    # State transitions (called by the simulation engine)
    # ------------------------------------------------------------------

    def infect(self, time_step: int) -> None:
        """
        Transition S → I at the given time step.

        Raises
        ------
        ValueError
            If the agent is not currently Susceptible.
        """
        if self.state != HealthState.S:
            raise ValueError(
                f"Agent {self.agent_id} cannot be infected from state {self.state.value}"
            )
        self.state = HealthState.I
        self.infection_time = time_step

    def recover(self, time_step: int) -> None:
        """
        Transition I → R at the given time step.

        Raises
        ------
        ValueError
            If the agent is not currently Infected.
        """
        if self.state != HealthState.I:
            raise ValueError(
                f"Agent {self.agent_id} cannot recover from state {self.state.value}"
            )
        self.state = HealthState.R
        self.recovery_time = time_step
        if self.infection_time is not None:
            self.infection_duration = time_step - self.infection_time
        else:
            self.infection_duration = 0

    def reset(self) -> None:
        """Reset the agent to a clean Susceptible state."""
        self.state = HealthState.S
        self.infection_time = None
        self.recovery_time = None
        self.infection_duration = None

    # ------------------------------------------------------------------
    # Representation #
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Agent(id={self.agent_id}, state={self.state.value}, "
            f"degree={self.degree()}, infection_time={self.infection_time})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Agent):
            return NotImplemented
        return self.agent_id == other.agent_id

    def __hash__(self) -> int:
        return hash(self.agent_id)
