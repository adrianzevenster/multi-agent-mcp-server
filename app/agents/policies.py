"""
Per-agent capability policies.

The agent loop enforces protocol; what each agent is allowed to do lives
here as data: its system prompt, whether it may call tools, and whether
its output must pass the ad compliance gate. Adding an agent is a new
AgentPolicy entry, not surgery on the loop.

Flags preserve the pre-refactor behavior exactly, including the split
between "fastfinance" (tool-calling variant used by the ads fastpath)
and "fastfinance_ads" (prompt-only variant used by the UI).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet

from app.agents.system_prompts import (
    DEFAULT_SYSTEM,
    FAST_FINANCE_SYSTEM,
    HARD_KNOCKS_SYSTEM,
)


@dataclass(frozen=True)
class AgentPolicy:
    name: str                    # canonical name
    aliases: FrozenSet[str]      # accepted agent_name values (lowercased)
    system_prompt: str
    tools_enabled: bool          # may emit tool_call messages
    ad_compliance: bool          # output must pass the ad compliance gate


DEFAULT_POLICY = AgentPolicy(
    name="default",
    aliases=frozenset({"default", "sme_business"}),
    system_prompt=DEFAULT_SYSTEM.strip(),
    tools_enabled=True,
    ad_compliance=False,
)

POLICIES = [
    DEFAULT_POLICY,
    AgentPolicy(
        name="fastfinance",
        aliases=frozenset({"fastfinance", "fast_finance"}),
        system_prompt=FAST_FINANCE_SYSTEM.strip(),
        tools_enabled=True,
        ad_compliance=True,
    ),
    AgentPolicy(
        name="fastfinance_ads",
        aliases=frozenset({"fastfinance_ads", "ads"}),
        system_prompt=FAST_FINANCE_SYSTEM.strip(),
        tools_enabled=False,
        ad_compliance=True,
    ),
    AgentPolicy(
        name="school_of_hard_knocks",
        aliases=frozenset({"school_of_hard_knocks", "hardknocks", "hard_knocks", "coach"}),
        system_prompt=HARD_KNOCKS_SYSTEM.strip(),
        tools_enabled=False,
        ad_compliance=False,
    ),
]

_BY_ALIAS = {alias: p for p in POLICIES for alias in p.aliases}


def policy_for(agent_name: str) -> AgentPolicy:
    key = (agent_name or "default").lower().strip()
    return _BY_ALIAS.get(key, DEFAULT_POLICY)
