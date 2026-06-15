"""Tests for the multi-agent debate engine."""
from __future__ import annotations

import pytest
from debate.engine import (
    Argument, Debate, DebateEngine, DebateOutcome, DebateRole, DebateVerdict
)


@pytest.fixture
def channel_manager_mock():
    from unittest.mock import MagicMock
    mgr = MagicMock()
    mgr.publish_debate_vote = MagicMock(return_value="1-0")
    return mgr


@pytest.fixture
def engine(channel_manager_mock):
    return DebateEngine(channel_manager=channel_manager_mock)


def test_open_debate(engine):
    debate = engine.open_debate(
        task_id="task-1",
        topic="Should we use PostgreSQL or MongoDB?",
        proposal="Use PostgreSQL with JSONB for hybrid workloads",
    )
    assert debate.debate_id is not None
    assert debate.status == "open"
    assert debate.topic == "Should we use PostgreSQL or MongoDB?"


def test_submit_argument(engine):
    debate = engine.open_debate(task_id="t1", topic="DB choice", proposal="Use Postgres")
    arg = Argument(
        debate_id=debate.debate_id,
        author_role=DebateRole.PROPONENT,
        author_agent_id="proponent-001",
        claim="PostgreSQL ACID guarantees prevent data loss",
        evidence=[{"type": "doc", "content": "PostgreSQL docs on ACID", "source": "pg.docs"}],
        confidence=0.85,
    )
    success = engine.submit_argument(debate.debate_id, arg)
    assert success is True
    assert len(debate.arguments) == 1


def test_submit_argument_to_closed_debate(engine):
    debate = engine.open_debate(task_id="t2", topic="Topic", proposal="Prop")
    debate.status = "closed"
    arg = Argument(author_role=DebateRole.OPPONENT, claim="Counter")
    result = engine.submit_argument(debate.debate_id, arg)
    assert result is False


def test_advance_round(engine):
    debate = engine.open_debate(task_id="t3", topic="Topic", proposal="Prop")
    new_round = engine.advance_round(debate.debate_id)
    assert new_round == 1
    new_round2 = engine.advance_round(debate.debate_id)
    assert new_round2 == 2


def test_synthesize_verdict_proponent_wins(engine):
    debate = engine.open_debate(task_id="t4", topic="Topic", proposal="Prop")

    # Add strong proponent arguments
    for i in range(3):
        engine.submit_argument(debate.debate_id, Argument(
            author_role=DebateRole.PROPONENT,
            author_agent_id="pro-1",
            claim=f"Strong pro argument {i}",
            evidence=[{"type": "code", "content": "code snippet", "source": "file.py:10"}] * 2,
            confidence=0.9,
        ))

    # Add weak opponent argument
    engine.submit_argument(debate.debate_id, Argument(
        author_role=DebateRole.OPPONENT,
        author_agent_id="opp-1",
        claim="Weak con argument",
        evidence=[],
        confidence=0.2,
    ))

    verdict = engine.synthesize_verdict(debate.debate_id, moderator_agent_id="mod-1")
    assert verdict.outcome == DebateOutcome.PROCEED
    assert verdict.moderator_agent_id == "mod-1"
    assert debate.status == "closed"


def test_synthesize_verdict_opponent_wins(engine):
    debate = engine.open_debate(task_id="t5", topic="Topic", proposal="Prop")

    engine.submit_argument(debate.debate_id, Argument(
        author_role=DebateRole.PROPONENT,
        claim="Weak pro",
        confidence=0.1,
    ))

    for i in range(3):
        engine.submit_argument(debate.debate_id, Argument(
            author_role=DebateRole.OPPONENT,
            claim=f"Strong con {i}",
            evidence=[{"type": "metric", "content": "latency p99=500ms", "source": "grafana"}] * 3,
            confidence=0.95,
        ))

    verdict = engine.synthesize_verdict(debate.debate_id, moderator_agent_id="mod-1")
    assert verdict.outcome in (DebateOutcome.REFINE, DebateOutcome.ESCALATE)


def test_high_stakes_escalates_on_tie(engine):
    debate = engine.open_debate(
        task_id="t6", topic="Critical architecture",
        proposal="Rewrite everything",
        high_stakes=True,
    )

    # Balanced arguments → tie → ESCALATE for high stakes
    engine.submit_argument(debate.debate_id, Argument(
        author_role=DebateRole.PROPONENT, claim="Pro", confidence=0.5
    ))
    engine.submit_argument(debate.debate_id, Argument(
        author_role=DebateRole.OPPONENT, claim="Con", confidence=0.5
    ))

    verdict = engine.synthesize_verdict(debate.debate_id, moderator_agent_id="mod-1")
    # High stakes + close scores → ESCALATE
    assert verdict.outcome in (DebateOutcome.ESCALATE, DebateOutcome.REFINE)


def test_debate_to_dict(engine):
    debate = engine.open_debate(task_id="t7", topic="T", proposal="P")
    d = debate.to_dict()
    assert d["task_id"] == "t7"
    assert d["status"] == "open"
    assert "debate_id" in d


def test_verdict_to_dict(engine):
    debate = engine.open_debate(task_id="t8", topic="T", proposal="P")
    engine.submit_argument(debate.debate_id, Argument(
        author_role=DebateRole.PROPONENT, claim="Pro", confidence=0.8
    ))
    verdict = engine.synthesize_verdict(debate.debate_id, "mod-1")
    d = verdict.to_dict()
    assert "outcome" in d
    assert "evidence_score" in d
    assert "requires_human_gate" in d


def test_nonexistent_debate_returns_none(engine):
    result = engine.get_debate("no-such-id")
    assert result is None


def test_advance_nonexistent_debate_raises(engine):
    with pytest.raises(ValueError, match="not found"):
        engine.advance_round("ghost-debate")
