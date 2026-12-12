"""
Compliance checking for generated ad copy.

The brand guidelines live as data (data/rag_resources/), but the model can
still ignore them at generation time. This module makes the rules enforceable:
forbidden claims are rejected outright, and numeric/monetary claims are only
allowed when they appear in the retrieved context the generation was grounded
on. Observed in production: "instant access to funds" and an invented
"up to N1M in credit", both forbidden by the seeded guidelines.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

# Forbidden claims per the Fast Finance brand guidelines
# (data/rag_resources/fastfinance_brand.md). Patterns are deliberately broad:
# over-blocking is the safe direction for financial copy. Word separators use
# [\s-]+ so hyphenated evasions ("guaranteed-approval", "no-credit-checks")
# are caught alongside the spaced forms.
FORBIDDEN_CLAIMS = [
    (r"\bguaranteed?[\s-]+approval\b", "guaranteed approval"),
    (r"\binstant(?:ly)?\b", "instant claim"),
    (r"\bimmediate[\s-]+(?:access|approval|funds)\b", "immediacy claim"),
    (r"\bsame[-\s]?day\b", "same-day timeline"),
    (r"\b24[\s-]*hours?\b", "24-hour timeline"),
    (r"\bwithin[\s-]+\d+[\s-]*(?:minutes?|hours?|days?)\b", "approval timeline"),
    (r"\bapproved?[\s-]+(?:today|now|fast|quickly)\b", "approval speed claim"),
    (r"\bget[\s-]+approved\b", "approval promise"),
    (r"\brisk[-\s]?free\b", "risk-free claim"),
    (r"\beveryone[\s-]+qualifies\b", "universal eligibility claim"),
    (r"\bno[\s-]+credit[\s-]+checks?\b", "no-credit-check claim"),
]

REQUIRED_DISCLAIMER = "T&Cs and eligibility apply."

# Monetary amounts, rates, and "up to X" style quantity claims.
_CLAIM_TOKEN_PATTERNS = [
    r"(?:₦|\$|€|£)\s?\d[\d,.]*\s*(?:m|k|million|thousand|bn|billion)?",
    r"\b(?:NGN|ZAR|USD|KES|GHS)\s?\d[\d,.]*\s*(?:m|k|million|thousand)?",
    r"\b[NR]\s?\d[\d,.]*\s*(?:m|k|million|thousand)\b",
    r"\b\d[\d,.]*\s*(?:m|k|million|thousand)?\s*(?:naira|rand|dollars?|shillings?)\b",
    r"\b\d+(?:\.\d+)?\s*%",
    r"\bup\s+to\s+\d[\d,.]*\b",
]
_CLAIM_TOKEN_RE = re.compile("|".join(_CLAIM_TOKEN_PATTERNS), re.IGNORECASE)


def _normalize_token(tok: str) -> str:
    return re.sub(r"[\s,]", "", tok).lower()


def extract_claim_tokens(text: str) -> List[str]:
    """Monetary/rate/quantity claims found in text, normalized for comparison."""
    return [_normalize_token(m.group(0)) for m in _CLAIM_TOKEN_RE.finditer(text or "")]


def find_violations(text: str, *, context: str = "") -> List[str]:
    """
    Compliance violations in a piece of ad text.

    context: the retrieved source text the generation was grounded on.
    Numeric claims present in the context are allowed; anything else numeric
    is treated as invented.
    """
    violations: List[str] = []
    t = text or ""

    for pattern, label in FORBIDDEN_CLAIMS:
        if re.search(pattern, t, flags=re.IGNORECASE):
            violations.append(f"forbidden claim: {label}")

    allowed = set(extract_claim_tokens(context))
    for tok in extract_claim_tokens(t):
        if tok not in allowed:
            violations.append(f"invented figure: {tok!r} not present in retrieved context")

    return violations


def validate_ad_payload(payload: Dict[str, Any], *, context: str = "") -> List[str]:
    """
    Schema and compliance validation of a Fast Finance ad payload.
    Returns a list of violations; empty list means the payload is acceptable.
    """
    violations: List[str] = []

    ads = payload.get("ads")
    if not isinstance(ads, list) or len(ads) != 3:
        violations.append("schema: ads must be a list of exactly 3")
        ads = ads if isinstance(ads, list) else []

    for i, ad in enumerate(ads, 1):
        if not isinstance(ad, dict):
            violations.append(f"schema: ad {i} is not an object")
            continue
        primary = ad.get("primary_text") or ""
        if REQUIRED_DISCLAIMER not in primary:
            violations.append(f"ad {i}: missing required disclaimer {REQUIRED_DISCLAIMER!r}")
        ad_text = " ".join(str(ad.get(k) or "") for k in ("headline", "primary_text", "cta"))
        for v in find_violations(ad_text, context=context):
            violations.append(f"ad {i}: {v}")

    return violations
