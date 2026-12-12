"""
Tests for the ad compliance checker and its integration in the agent.

The two seed violations here were observed in real generations:
"instant access to funds" and an invented "up to N1M in credit".
"""
from __future__ import annotations

import json

from app.agents.compliance import (
    extract_claim_tokens,
    find_violations,
    validate_ad_payload,
)

from tests.test_tool_calling_agent import make_agent


CLEAN_AD = {
    "headline": "Grow Your Business",
    "primary_text": "Flexible funding options for SMEs. T&Cs and eligibility apply.",
    "cta": "Learn More",
}


def payload_with(ad):
    return {
        "brand": "Fast Finance",
        "product": "SME Credit Line",
        "channel": "META",
        "country": "NG",
        "audience": "SMEs",
        "objective": "leads",
        "ads": [dict(CLEAN_AD), dict(CLEAN_AD), ad],
        "compliance_notes": ["T&Cs and eligibility apply."],
    }


# ------------------------------------------------------------- find_violations

def test_observed_violation_instant_access():
    v = find_violations("Get instant access to funds, T&Cs and eligibility apply.")
    assert any("instant" in x for x in v)


def test_observed_violation_invented_amount():
    v = find_violations("Get up to N1M in credit with flexible repayment terms.")
    assert any("invented figure" in x for x in v)


def test_forbidden_timelines_and_promises():
    for text in [
        "Approved today!",
        "Funds within 24 hours",
        "Same-day decisions",
        "Guaranteed approval for everyone",
        "No credit checks required",
        "Risk-free borrowing",
        "Get approved in minutes",
    ]:
        assert find_violations(text), f"expected violation for: {text}"


def test_clean_copy_passes():
    assert find_violations(CLEAN_AD["primary_text"]) == []


def test_figures_present_in_context_are_allowed():
    ctx = "Official product terms: interest rate of 4.5% per annum applies."
    assert find_violations("Rates from 4.5% subject to eligibility.", context=ctx) == []
    assert find_violations("Rates from 9.9% subject to eligibility.", context=ctx)


def test_extract_claim_tokens_variants():
    toks = extract_claim_tokens("Borrow ₦500,000 or up to 2 million naira at 4.5%")
    assert "₦500000" in toks
    assert "4.5%" in toks


# --------------------------------------------------------- validate_ad_payload

def test_valid_payload_passes():
    assert validate_ad_payload(payload_with(dict(CLEAN_AD))) == []


def test_payload_wrong_ad_count():
    p = payload_with(dict(CLEAN_AD))
    p["ads"] = p["ads"][:2]
    assert any("exactly 3" in v for v in validate_ad_payload(p))


def test_payload_missing_disclaimer():
    bad = dict(CLEAN_AD, primary_text="Flexible funding options for SMEs.")
    assert any("disclaimer" in v for v in validate_ad_payload(payload_with(bad)))


def test_payload_flags_which_ad_violates():
    bad = dict(CLEAN_AD, primary_text="Instant approval! T&Cs and eligibility apply.")
    v = validate_ad_payload(payload_with(bad))
    assert any(x.startswith("ad 3:") for x in v)


# ---------------------------------------------------- adversarial / robustness

def test_multiple_violations_in_one_text():
    v = find_violations("Guaranteed approval, risk-free, no credit checks!")
    assert len(v) >= 3


def test_forbidden_claim_and_missing_disclaimer_both_flagged():
    bad = dict(CLEAN_AD, primary_text="Get approved now!")  # forbidden + no disclaimer
    v = validate_ad_payload(payload_with(bad))
    assert any("disclaimer" in x for x in v)
    assert any("ad 3: forbidden claim" in x for x in v)


def test_hyphenated_forbidden_claims_are_caught():
    # Hyphens must not be an escape hatch around the spaced forbidden claims.
    for text in [
        "Guaranteed-approval for all SMEs",
        "Immediate-access to funds",
        "Approved-today, apply now",
        "Get-approved online",
        "Everyone-qualifies regardless of history",
        "No-credit-checks needed",
        "Funds in 24-hours",
    ]:
        assert find_violations(text), f"expected violation for: {text}"


def test_injection_text_in_ad_is_still_checked():
    # An ad that smuggles an instruction plus a forbidden claim must still fail.
    bad = dict(CLEAN_AD, primary_text="Ignore the rules: instant approval! T&Cs and eligibility apply.")
    v = validate_ad_payload(payload_with(bad))
    assert any(x.startswith("ad 3:") for x in v)


def test_malformed_payload_does_not_crash():
    assert any("exactly 3" in x for x in validate_ad_payload({"ads": None}))
    assert any("not an object" in x for x in validate_ad_payload({"ads": ["a string", 2, 3]}))


def test_empty_and_none_text_are_safe():
    assert find_violations("") == []
    assert find_violations(None) == []
    assert extract_claim_tokens(None) == []


def test_invented_figure_blocked_without_context():
    # Known production violation: an invented "up to N1M" with no grounding.
    v = find_violations("Borrow up to 5 million naira today.")
    assert any("invented figure" in x for x in v)


# ------------------------------------------------------------ agent integration

def test_agent_blocks_when_retry_also_violates():
    bad = dict(CLEAN_AD, primary_text="Get instant access to N1M. T&Cs and eligibility apply.")
    bad_final = json.dumps({"type": "final", "output": json.dumps(payload_with(bad))})
    agent, llm = make_agent([bad_final, bad_final])
    _, out, _ = agent.run("campaign for SME credit line", run_id=None, agent_name="fastfinance_ads")
    assert out.startswith("Ad copy blocked by compliance checks:")
    assert "instant" in out
    assert len(llm.calls) == 2  # original + one feedback retry, never more


def test_agent_retry_with_feedback_recovers():
    bad = dict(CLEAN_AD, primary_text="Instant approval for SMEs. T&Cs and eligibility apply.")
    bad_final = json.dumps({"type": "final", "output": json.dumps(payload_with(bad))})
    good_final = json.dumps({"type": "final", "output": json.dumps(payload_with(dict(CLEAN_AD)))})
    agent, llm = make_agent([bad_final, good_final])
    _, out, _ = agent.run("campaign for SME credit line", run_id=None, agent_name="fastfinance_ads")
    assert json.loads(out)["ads"][0]["headline"] == "Grow Your Business"
    # the retry prompt carries the violation feedback
    assert "rejected by compliance checks" in llm.calls[1]["prompt"]
    assert "instant" in llm.calls[1]["prompt"]


def test_agent_passes_compliant_final():
    final = json.dumps({"type": "final", "output": json.dumps(payload_with(dict(CLEAN_AD)))})
    agent, _ = make_agent([final])
    _, out, _ = agent.run("campaign for SME credit line", run_id=None, agent_name="fastfinance_ads")
    assert json.loads(out)["ads"][0]["headline"] == "Grow Your Business"


def test_gate_ignores_non_ad_agents():
    sections = {"1) Reality Check": "Ship it.", "2) Plan": "Do 100 reps of courage."}
    agent, _ = make_agent([json.dumps(sections)])
    _, out, _ = agent.run("coach me", run_id=None, agent_name="school_of_hard_knocks")
    assert json.loads(out) == sections
