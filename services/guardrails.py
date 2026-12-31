"""Post-generation grounding guardrails to prevent LLM hallucinations."""

from __future__ import annotations

import re
from dataclasses import dataclass

from graph.schemas import ProductResult, ReturnEligibility


@dataclass
class GuardrailResult:
    passed: bool
    violations: list[str]


def _extract_prices(text: str) -> list[float]:
    return [float(m.group(1)) for m in re.finditer(r"\$(\d+(?:\.\d{1,2})?)", text)]


def verify_shopper_reply(
    reply: str,
    products: list[ProductResult],
    *,
    max_price: float | None = None,
    relaxed_price: bool = False,
    lowest_matching_price: float | None = None,
) -> GuardrailResult:
    """Verify the LLM shopper reply is strictly grounded in retrieved DB results."""
    violations: list[str] = []
    if not reply or not reply.strip():
        return GuardrailResult(passed=False, violations=["Empty reply"])

    if not products:
        return GuardrailResult(passed=True, violations=[])

    reply_lower = reply.lower()

    # 1. At least one retrieved product title must appear in the reply (no invented products)
    matched_products = [p for p in products if p.title.lower() in reply_lower]
    if not matched_products:
        violations.append("Reply does not mention any retrieved product title.")

    # 2. Every dollar amount in the reply must match a real retrieved price or constraint
    allowed_prices: set[float] = {round(p.price, 2) for p in products}
    allowed_prices.update(round(p.compare_at_price, 2) for p in products)
    if max_price is not None:
        allowed_prices.add(round(max_price, 2))
    if lowest_matching_price is not None:
        allowed_prices.add(round(lowest_matching_price, 2))

    for price in _extract_prices(reply):
        if round(price, 2) not in allowed_prices:
            violations.append(f"Unverified price ${price:.2f} not found in retrieved facts.")

    # 3. If relaxed price is active and reply says "lowest", ensure the lowest price is stated
    if relaxed_price and lowest_matching_price is not None:
        if "lowest" in reply_lower:
            prices_in_reply = {round(p, 2) for p in _extract_prices(reply)}
            if round(lowest_matching_price, 2) not in prices_in_reply:
                violations.append(
                    f"Reply claims 'lowest' price without mentioning the true lowest price (${lowest_matching_price:.2f})."
                )

    return GuardrailResult(passed=len(violations) == 0, violations=violations)


def verify_support_reply(reply: str, eligibility: ReturnEligibility) -> GuardrailResult:
    """Verify the LLM support reply does not contradict deterministic return policy."""
    violations: list[str] = []
    if not reply or not reply.strip():
        return GuardrailResult(passed=False, violations=["Empty reply"])

    reply_lower = reply.lower()

    if not eligibility.eligible:
        forbidden_positive = [
            "qualifies for a full refund",
            "eligible for a full refund",
            "eligible for a return",
            "qualifies for store credit",
        ]
        for phrase in forbidden_positive:
            if phrase in reply_lower:
                violations.append(f"Policy contradiction: reply says '{phrase}' but eligible=False.")

    if eligibility.refund_type == "exchange_only" and "full refund" in reply_lower:
        if "no refund" not in reply_lower and "no full refund" not in reply_lower:
            violations.append("Policy contradiction: exchange_only item mentions 'full refund'.")

    return GuardrailResult(passed=len(violations) == 0, violations=violations)
