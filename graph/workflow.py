from __future__ import annotations

import logging
import re
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

from config import get_settings
from db.models import ChatMessage, ChatSession
from graph.schemas import (
    ChatResponse,
    ProductResult,
    ProductSearchFilters,
    ReturnEligibility,
    RouteDecision,
    RouteType,
)
from services.guardrails import verify_shopper_reply, verify_support_reply
from services.order_service import OrderService
from services.search_service import SearchService, parse_filters_fallback

logger = logging.getLogger(__name__)


class AssistantState(TypedDict, total=False):
    session_id: str
    customer_id: str | None
    message: str
    route: RouteType
    filters: ProductSearchFilters
    products: list[ProductResult]
    relaxed_price: bool
    lowest_matching_price: float | None
    return_eligibility: ReturnEligibility | None
    reply: str


def _extract_text(content: Any) -> str:
    """Normalize LangChain/Gemini response content (str or list of content blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content)


def _get_llm(temperature: float = 0.0) -> Any | None:
    settings = get_settings()
    if not settings.google_api_key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        temperature=temperature,
        google_api_key=settings.google_api_key,
    )


def _route_fallback(message: str) -> RouteType:
    q = message.lower()
    if re.search(r"\b(?:order|return|refund|exchange|cancel|o\d{3,})\b", q):
        return "SUPPORT"
    if re.search(
        r"\b(?:dress|dresses|size|price|under|below|sale|lace|modest|cocktail|evening|bridal|prom|recommend|show)\b",
        q,
    ):
        return "SHOPPING"
    return "GENERAL"


def _extract_order_id(message: str) -> str | None:
    m = re.search(r"\b(O?\d{3,6})\b", message, re.IGNORECASE)
    return m.group(1).upper() if m else None


def _extract_exchange_size(message: str) -> str | None:
    m = re.search(r"exchange.*?\bsize\s*([a-z0-9]+)\b", message, re.IGNORECASE)
    return m.group(1).upper() if m else None


def _get_or_create_session(db: Session, session_id: str, customer_id: str | None) -> ChatSession:
    session = db.get(ChatSession, session_id)
    if session is None:
        session = ChatSession(session_id=session_id, customer_id=customer_id, last_product_ids=[])
        db.add(session)
        db.commit()
    elif customer_id and session.customer_id is None:
        session.customer_id = customer_id
        db.commit()
    return session


def build_workflow(db: Session) -> Any:
    search_service = SearchService(db)
    order_service = OrderService(db)
    router_llm = _get_llm(temperature=0.0)
    responder_llm = _get_llm(temperature=0.2)

    def router_node(state: AssistantState) -> AssistantState:
        msg = state["message"]
        route: RouteType | None = None
        if router_llm is not None:
            try:
                structured = router_llm.with_structured_output(RouteDecision)
                decision = structured.invoke(
                    "Classify this retail customer message into SHOPPING, SUPPORT, or GENERAL:\n"
                    f"{msg}"
                )
                route = decision.route
            except Exception as exc:
                logger.warning("LLM routing failed, using fallback: %s", exc)
        if route is None:
            route = _route_fallback(msg)
        return {"route": route}

    def shopper_node(state: AssistantState) -> AssistantState:
        msg = state["message"]
        known_tags = search_service.get_known_tags()
        filters: ProductSearchFilters | None = None

        if router_llm is not None:
            try:
                structured = router_llm.with_structured_output(ProductSearchFilters)
                filters = structured.invoke(
                    "Extract structured product search filters from this customer request.\n"
                    f"Available tags: {', '.join(sorted(known_tags)[:40])}\n"
                    f"Customer request: {msg}"
                )
            except Exception as exc:
                logger.warning("LLM filter extraction failed, using fallback: %s", exc)

        if filters is None:
            filters = parse_filters_fallback(msg, known_tags=known_tags)

        search_resp = search_service.search(filters)
        products = search_resp.results

        if not products:
            reply = (
                "I couldn't find any dresses matching all of those filters right now. "
                "Try increasing your price range, removing one style tag, or checking another size."
            )
            return {
                "filters": filters,
                "products": [],
                "relaxed_price": False,
                "lowest_matching_price": None,
                "reply": reply,
            }

        top = products[0]
        reply = ""
        if responder_llm is not None:
            try:
                summary_lines = [
                    f"- {p.title} | Vendor: {p.vendor} | Price: ${p.price:.2f} | "
                    f"On Sale: {'Yes' if p.is_sale else 'No'} | "
                    f"Sizes: {', '.join(p.available_sizes)} | "
                    f"Popularity Score: {p.bestseller_score}/100 | "
                    f"Tags: {', '.join(p.tags)}"
                    for p in products
                ]
                prefix = ""
                if search_resp.relaxed_price and search_resp.lowest_matching_price is not None:
                    prefix = (
                        f"STRICT FACT: Nothing matched under ${filters.max_price:.2f}. "
                        f"The true lowest-priced matching option is ${search_resp.lowest_matching_price:.2f}. "
                        "Mention that exact lowest price and recommend the first (lowest-priced) item below.\n"
                    )
                prompt = (
                    "You are a factual, zero-hallucination retail personal shopper.\n"
                    "Use ONLY the exact facts provided below. Do NOT invent prices, sizes, or claims.\n"
                    "Always recommend ONE item (the first match in the list) using this exact bullet format:\n"
                    "I recommend **<Title>** by **<Vendor>**:\n"
                    "- **Price:** $<Price> (On Sale / Regular Price)\n"
                    "- **Available sizes:** <sizes>\n"
                    "- **Popularity score:** <score>/100\n"
                    "- **Styles:** <tags>\n\n"
                    f"Customer request: {msg}\n{prefix}\nMatches (sorted):\n" + "\n".join(summary_lines)
                )
                candidate = _extract_text(responder_llm.invoke(prompt).content)
                check = verify_shopper_reply(
                    candidate,
                    products,
                    max_price=filters.max_price,
                    relaxed_price=search_resp.relaxed_price,
                    lowest_matching_price=search_resp.lowest_matching_price,
                )
                if check.passed:
                    reply = candidate
                else:
                    logger.warning("Shopper guardrail rejected LLM reply: %s", check.violations)
            except Exception as exc:
                logger.warning("LLM shopper response failed, using fallback: %s", exc)

        if not reply:
            reply = _format_shopper_fallback(
                top, search_resp.relaxed_price, filters.max_price, search_resp.lowest_matching_price
            )

        return {
            "filters": filters,
            "products": products,
            "relaxed_price": search_resp.relaxed_price,
            "lowest_matching_price": search_resp.lowest_matching_price,
            "reply": reply,
        }

    def support_node(state: AssistantState) -> AssistantState:
        msg = state["message"]
        order_id = _extract_order_id(msg)
        if not order_id:
            return {
                "return_eligibility": None,
                "reply": "I'd be happy to help with your order or return! Please share your order ID (for example, O0001).",
            }

        exchange_size = _extract_exchange_size(msg)
        eligibility = order_service.evaluate_return(
            order_id,
            customer_id=state.get("customer_id"),
            requested_exchange_size=exchange_size,
        )
        if eligibility is None:
            return {
                "return_eligibility": None,
                "reply": f"I couldn't find order {order_id}. Please double-check the order ID and try again.",
            }

        reply = ""
        if responder_llm is not None:
            try:
                prompt = (
                    "You are a factual retail support associate. Explain the return decision clearly and concisely "
                    "using ONLY the exact JSON facts below (product name, vendor, order date, days since purchase, policy rule). "
                    "Do NOT contradict `eligible` or `refund_type`:\n\n"
                    f"{eligibility.model_dump_json(indent=2)}"
                )
                candidate = _extract_text(responder_llm.invoke(prompt).content)
                check = verify_support_reply(candidate, eligibility)
                if check.passed:
                    reply = candidate
                else:
                    logger.warning("Support guardrail rejected LLM reply: %s", check.violations)
            except Exception as exc:
                logger.warning("LLM support response failed, using fallback: %s", exc)

        if not reply:
            reply = eligibility.reason

        return {"return_eligibility": eligibility, "reply": reply}

    def general_node(state: AssistantState) -> AssistantState:
        return {
            "reply": (
                "Hi! I can help you with:\n"
                "- Product recommendations (by style, size, price, or sale)\n"
                "- Order lookups, returns, refunds, and size exchanges"
            )
        }

    def pick_next(state: AssistantState) -> str:
        return state.get("route", "GENERAL")

    graph = StateGraph(AssistantState)
    graph.add_node("router", router_node)
    graph.add_node("SHOPPING", shopper_node)
    graph.add_node("SUPPORT", support_node)
    graph.add_node("GENERAL", general_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges("router", pick_next, {"SHOPPING": "SHOPPING", "SUPPORT": "SUPPORT", "GENERAL": "GENERAL"})
    graph.add_edge("SHOPPING", END)
    graph.add_edge("SUPPORT", END)
    graph.add_edge("GENERAL", END)

    return graph.compile()


def _format_shopper_fallback(
    top: ProductResult,
    relaxed_price: bool,
    max_price: float | None,
    lowest_matching_price: float | None,
) -> str:
    prefix = ""
    if relaxed_price and max_price is not None and lowest_matching_price is not None:
        prefix = (
            f"No dresses were found under ${max_price:.2f}. "
            f"The lowest matching option starts at ${lowest_matching_price:.2f}.\n\n"
        )
    return (
        f"{prefix}I recommend **{top.title}** by {top.vendor}:\n"
        f"- Price: ${top.price:.2f}{' (On Sale)' if top.is_sale else ''}\n"
        f"- Available sizes: {', '.join(top.available_sizes) or 'Out of stock'}\n"
        f"- Popularity score: {top.bestseller_score}/100\n"
        f"- Styles: {', '.join(top.tags)}"
    )


def run_chat_turn(
    db: Session,
    *,
    session_id: str,
    message: str,
    customer_id: str | None = None,
) -> ChatResponse:
    session = _get_or_create_session(db, session_id=session_id, customer_id=customer_id)
    app = build_workflow(db)

    result: AssistantState = app.invoke(
        {
            "session_id": session_id,
            "customer_id": customer_id,
            "message": message,
        }
    )

    route: RouteType = result.get("route", "GENERAL")
    reply = _extract_text(result.get("reply", ""))
    products = result.get("products", [])
    eligibility = result.get("return_eligibility")

    # Persist conversation & last shown product IDs per session (no global mutable state)
    db.add(ChatMessage(session_id=session_id, role="user", route=route, content=message))
    db.add(ChatMessage(session_id=session_id, role="assistant", route=route, content=reply))
    if products:
        session.last_product_ids = [p.product_id for p in products]
    db.commit()

    return ChatResponse(
        session_id=session_id,
        route=route,
        reply=reply,
        products=products,
        return_eligibility=eligibility,
    )
