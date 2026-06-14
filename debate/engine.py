"""
CodeForgeV2 — Multi-Agent Debate Engine
Structured JSON argumentation with cited code snippets and test cases.
"""
from __future__ import annotations

import json
import uuid
import time
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger(__name__)


class DebateOutcome(str, Enum):
    PROCEED = "proceed"
    REFINE = "refine"
    ESCALATE = "escalate"   # requires human gate


class DebateRole(str, Enum):
    PROPONENT = "proponent"
    OPPONENT = "opponent"
    MODERATOR = "moderator"
    ADVOCATE = "advocate"   # user impact
    CRITIC = "critic"       # maintainability


@dataclass
class Argument:
    """A single structured argument in a debate round."""
    arg_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    debate_id: str = ""
    round_num: int = 1
    author_role: DebateRole = DebateRole.PROPONENT
    author_agent_id: str = ""
    claim: str = ""
    evidence: list[dict[str, str]] = field(default_factory=list)
    # evidence items: {"type": "code|test|metric|doc", "content": "...", "source": "file:line"}
    confidence: float = 0.0   # 0.0 - 1.0
    counter_to: Optional[str] = None   # arg_id this counters
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "arg_id": self.arg_id,
            "debate_id": self.debate_id,
            "round": self.round_num,
            "role": self.author_role.value,
            "agent_id": self.author_agent_id,
            "claim": self.claim,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "counter_to": self.counter_to,
            "timestamp": self.timestamp,
        }


@dataclass
class DebateVerdict:
    """Moderator's final synthesized verdict."""
    verdict_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    debate_id: str = ""
    outcome: DebateOutcome = DebateOutcome.REFINE
    reasoning: str = ""
    winning_args: list[str] = field(default_factory=list)   # arg_ids
    rejected_args: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)     # if REFINE: conditions to meet
    moderator_agent_id: str = ""
    timestamp: float = field(default_factory=time.time)
    evidence_score: float = 0.0
    requires_human_gate: bool = False

    def to_dict(self) -> dict:
        return {
            "verdict_id": self.verdict_id,
            "debate_id": self.debate_id,
            "outcome": self.outcome.value,
            "reasoning": self.reasoning,
            "winning_args": self.winning_args,
            "rejected_args": self.rejected_args,
            "conditions": self.conditions,
            "moderator": self.moderator_agent_id,
            "evidence_score": self.evidence_score,
            "requires_human_gate": self.requires_human_gate,
            "timestamp": self.timestamp,
        }


@dataclass
class Debate:
    """A complete debate session."""
    debate_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str = ""
    topic: str = ""
    proposal: str = ""   # the proposed solution/change being debated
    high_stakes: bool = False
    max_rounds: int = 3
    current_round: int = 0
    arguments: list[Argument] = field(default_factory=list)
    verdict: Optional[DebateVerdict] = None
    status: str = "open"  # open | closed | escalated
    created_at: float = field(default_factory=time.time)

    def add_argument(self, arg: Argument):
        arg.debate_id = self.debate_id
        self.arguments.append(arg)

    def get_round_args(self, round_num: int) -> list[Argument]:
        return [a for a in self.arguments if a.round_num == round_num]

    def to_dict(self) -> dict:
        return {
            "debate_id": self.debate_id,
            "task_id": self.task_id,
            "topic": self.topic,
            "proposal": self.proposal,
            "high_stakes": self.high_stakes,
            "rounds_completed": self.current_round,
            "argument_count": len(self.arguments),
            "status": self.status,
            "verdict": self.verdict.to_dict() if self.verdict else None,
        }


class DebateEngine:
    """
    Orchestrates multi-agent debates. Manages rounds, scores arguments,
    and synthesizes verdicts. Debates are stored in Redis for agent retrieval.
    """

    def __init__(self, channel_manager):
        self._channels = channel_manager
        self._debates: dict[str, Debate] = {}

    def open_debate(
        self,
        task_id: str,
        topic: str,
        proposal: str,
        high_stakes: bool = False,
        max_rounds: int = 3,
    ) -> Debate:
        debate = Debate(
            task_id=task_id,
            topic=topic,
            proposal=proposal,
            high_stakes=high_stakes,
            max_rounds=max_rounds,
        )
        self._debates[debate.debate_id] = debate
        logger.info(f"[Debate] Opened debate {debate.debate_id}: {topic[:60]}")
        return debate

    def submit_argument(self, debate_id: str, argument: Argument) -> bool:
        """Submit an argument to an open debate."""
        debate = self._debates.get(debate_id)
        if not debate or debate.status != "open":
            return False

        debate.add_argument(argument)

        # Publish to debate channel for real-time agent consumption
        self._channels.publish_debate_vote(
            task_id=debate.task_id,
            agent_id=argument.author_agent_id,
            vote=argument.to_dict(),
        )
        return True

    def advance_round(self, debate_id: str) -> int:
        """Move to next debate round. Returns new round number."""
        debate = self._debates.get(debate_id)
        if not debate:
            raise ValueError(f"Debate not found: {debate_id}")
        debate.current_round += 1
        logger.info(f"[Debate] {debate_id} → Round {debate.current_round}")
        return debate.current_round

    def synthesize_verdict(
        self,
        debate_id: str,
        moderator_agent_id: str,
    ) -> DebateVerdict:
        """
        Moderator synthesizes all arguments into a verdict.
        Scores evidence quality and confidence levels.
        """
        debate = self._debates.get(debate_id)
        if not debate:
            raise ValueError(f"Debate not found: {debate_id}")

        proponent_args = [a for a in debate.arguments if a.author_role == DebateRole.PROPONENT]
        opponent_args = [a for a in debate.arguments if a.author_role == DebateRole.OPPONENT]

        pro_score = self._score_arguments(proponent_args)
        con_score = self._score_arguments(opponent_args)

        # Determine outcome
        delta = pro_score - con_score
        if delta > 0.3:
            outcome = DebateOutcome.PROCEED
        elif delta < -0.2:
            outcome = DebateOutcome.REFINE
        else:
            outcome = DebateOutcome.ESCALATE if debate.high_stakes else DebateOutcome.REFINE

        verdict = DebateVerdict(
            debate_id=debate_id,
            outcome=outcome,
            reasoning=self._build_reasoning(proponent_args, opponent_args, pro_score, con_score),
            winning_args=[a.arg_id for a in proponent_args if a.confidence > 0.7],
            rejected_args=[a.arg_id for a in opponent_args if a.confidence < 0.4],
            moderator_agent_id=moderator_agent_id,
            evidence_score=(pro_score + con_score) / 2,
            requires_human_gate=debate.high_stakes and outcome == DebateOutcome.ESCALATE,
        )

        debate.verdict = verdict
        debate.status = "closed"
        logger.info(f"[Debate] Verdict for {debate_id}: {outcome.value} (pro={pro_score:.2f}, con={con_score:.2f})")
        return verdict

    def _score_arguments(self, args: list[Argument]) -> float:
        """Score a set of arguments by evidence quality and confidence."""
        if not args:
            return 0.0
        evidence_bonus = sum(
            0.1 * len(a.evidence) for a in args
        )
        confidence_avg = sum(a.confidence for a in args) / len(args)
        return min(1.0, confidence_avg + evidence_bonus)

    def _build_reasoning(
        self,
        pro_args: list[Argument],
        con_args: list[Argument],
        pro_score: float,
        con_score: float,
    ) -> str:
        lines = [
            f"Proponent score: {pro_score:.2f} ({len(pro_args)} arguments)",
            f"Opponent score: {con_score:.2f} ({len(con_args)} arguments)",
        ]
        if pro_args:
            strongest = max(pro_args, key=lambda a: a.confidence)
            lines.append(f"Strongest pro argument: {strongest.claim[:200]}")
        if con_args:
            strongest = max(con_args, key=lambda a: a.confidence)
            lines.append(f"Strongest con argument: {strongest.claim[:200]}")
        return " | ".join(lines)

    def get_debate(self, debate_id: str) -> Optional[Debate]:
        return self._debates.get(debate_id)
