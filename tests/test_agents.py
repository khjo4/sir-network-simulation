"""Tests for the Agent class and health-state transitions."""

import pytest

from src.agent import Agent, HealthState


class TestAgentInitialization:
    def test_default_state_is_susceptible(self):
        agent = Agent(0)
        assert agent.state == HealthState.S
        assert agent.is_susceptible()
        assert not agent.is_infected()
        assert not agent.is_recovered()

    def test_unique_id(self):
        a = Agent(5)
        assert a.agent_id == 5

    def test_negative_id_raises(self):
        with pytest.raises(ValueError):
            Agent(-1)

    def test_initial_times_are_none(self):
        a = Agent(1)
        assert a.infection_time is None
        assert a.recovery_time is None
        assert a.infection_duration is None


class TestNeighbors:
    def test_set_neighbors(self):
        a = Agent(0)
        a.set_neighbors([1, 2, 3])
        assert a.neighbors == [1, 2, 3]
        assert a.degree() == 3

    def test_self_loop_rejected(self):
        a = Agent(0)
        a.set_neighbors([0, 1, 2])
        assert 0 not in a.neighbors
        assert a.degree() == 2

    def test_duplicate_neighbors_removed(self):
        a = Agent(0)
        a.set_neighbors([1, 1, 2, 2, 3])
        assert a.neighbors == [1, 2, 3]


class TestStateTransitions:
    def test_infect_from_susceptible(self):
        a = Agent(0)
        a.infect(time_step=3)
        assert a.is_infected()
        assert a.infection_time == 3

    def test_cannot_infect_already_infected(self):
        a = Agent(0)
        a.infect(0)
        with pytest.raises(ValueError):
            a.infect(1)

    def test_cannot_infect_recovered(self):
        a = Agent(0)
        a.infect(0)
        a.recover(5)
        with pytest.raises(ValueError):
            a.infect(6)

    def test_recover_from_infected(self):
        a = Agent(0)
        a.infect(2)
        a.recover(7)
        assert a.is_recovered()
        assert a.recovery_time == 7
        assert a.infection_duration == 5

    def test_cannot_recover_from_susceptible(self):
        a = Agent(0)
        with pytest.raises(ValueError):
            a.recover(1)

    def test_reset(self):
        a = Agent(0)
        a.infect(1)
        a.recover(4)
        a.reset()
        assert a.is_susceptible()
        assert a.infection_time is None
        assert a.recovery_time is None
        assert a.infection_duration is None


class TestEquality:
    def test_equal_by_id(self):
        assert Agent(1) == Agent(1)

    def test_hash(self):
        s = {Agent(1), Agent(1), Agent(2)}
        assert len(s) == 2


