"""Tests for the per-agent capability policies."""
from __future__ import annotations

from app.agents.policies import DEFAULT_POLICY, POLICIES, policy_for
from app.agents.system_prompts import system_for_agent


def test_alias_resolution():
    assert policy_for("fastfinance_ads").name == "fastfinance_ads"
    assert policy_for("ads").name == "fastfinance_ads"
    assert policy_for("fast_finance").name == "fastfinance"
    assert policy_for("hardknocks").name == "school_of_hard_knocks"
    assert policy_for("coach").name == "school_of_hard_knocks"
    assert policy_for("sme_business").name == "default"


def test_unknown_and_empty_fall_back_to_default():
    assert policy_for("nonexistent") is DEFAULT_POLICY
    assert policy_for("") is DEFAULT_POLICY
    assert policy_for(None) is DEFAULT_POLICY


def test_capability_flags_preserved():
    assert policy_for("default").tools_enabled is True
    assert policy_for("fastfinance").tools_enabled is True
    assert policy_for("fastfinance_ads").tools_enabled is False
    assert policy_for("school_of_hard_knocks").tools_enabled is False

    assert policy_for("fastfinance").ad_compliance is True
    assert policy_for("fastfinance_ads").ad_compliance is True
    assert policy_for("default").ad_compliance is False
    assert policy_for("school_of_hard_knocks").ad_compliance is False


def test_aliases_are_unique_across_policies():
    seen = set()
    for p in POLICIES:
        overlap = seen & p.aliases
        assert not overlap, f"alias claimed twice: {overlap}"
        seen |= p.aliases


def test_system_for_agent_delegates_to_policy():
    for name in ["default", "fastfinance_ads", "school_of_hard_knocks", "unknown"]:
        assert system_for_agent(name) == policy_for(name).system_prompt
