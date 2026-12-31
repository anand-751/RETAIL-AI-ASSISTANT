from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

RouteType = Literal["SHOPPING", "SUPPORT", "GENERAL"]


class RouteDecision(BaseModel):
    route: RouteType = Field(
        description="SHOPPING for product search/recommendations, SUPPORT for orders/returns/refunds/exchanges, GENERAL for greetings or off-topic."
    )


class ProductSearchFilters(BaseModel):
    semantic_query: str = Field(
        default="",
        description="Free-text description of style, occasion, or look (e.g., 'elegant lace evening dress').",
    )
    max_price: float | None = Field(default=None, ge=0, description="Maximum price limit in USD.")
    min_price: float | None = Field(default=None, ge=0, description="Minimum price limit in USD.")
    size: str | None = Field(default=None, description="Requested garment size (e.g., '4', '8', '12').")
    tags: list[str] = Field(
        default_factory=list,
        description="Normalized lowercase style/occasion tags (e.g., ['lace', 'cocktail']).",
    )
    on_sale: bool | None = Field(default=None, description="True if user specifically asked for sale items.")
    vendor: str | None = Field(default=None, description="Specific brand/vendor name if requested.")
    limit: int = Field(default=5, ge=1, le=25)


class ProductResult(BaseModel):
    product_id: str
    title: str
    vendor: str
    price: float
    compare_at_price: float
    is_sale: bool
    is_clearance: bool
    bestseller_score: int
    tags: list[str]
    available_sizes: list[str]
    score: float | None = None


class ProductSearchResponse(BaseModel):
    results: list[ProductResult]
    relaxed_price: bool = False
    lowest_matching_price: float | None = None
    applied_filters: ProductSearchFilters
    cached: bool = False


class OrderDetail(BaseModel):
    order_id: str
    customer_id: str
    product_id: str
    product_title: str
    vendor: str
    size: str
    order_date: date
    price_paid: float
    status: str


class ReturnEligibility(BaseModel):
    order_id: str
    product_id: str
    product_title: str
    vendor: str
    item_type: Literal["normal", "sale", "clearance"]
    order_date: date
    days_since_purchase: int
    return_window_days: int
    eligible: bool
    refund_type: Literal["full_refund", "store_credit", "exchange_only", "final_sale"]
    policy_notes: str
    exchange_in_stock: bool | None = None
    reason: str


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=64)
    customer_id: str | None = None
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    session_id: str
    route: RouteType
    reply: str
    products: list[ProductResult] = Field(default_factory=list)
    return_eligibility: ReturnEligibility | None = None
