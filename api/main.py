from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from db.session import get_db, init_db
from graph.schemas import (
    ChatRequest,
    ChatResponse,
    OrderDetail,
    ProductSearchFilters,
    ProductSearchResponse,
    ReturnEligibility,
)
from graph.workflow import run_chat_turn
from services.order_service import OrderService
from services.search_service import SearchService


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Retail AI Assistant API",
    version="2.0.0",
    description="Scalable multi-agent retail assistant backed by PostgreSQL + pgvector, Redis, and LangGraph.",
    lifespan=lifespan,
)


@app.get("/health")
def health(db: Session = Depends(get_db)) -> dict[str, str]:
    db.execute(text("SELECT 1"))
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    return run_chat_turn(
        db,
        session_id=payload.session_id,
        message=payload.message,
        customer_id=payload.customer_id,
    )


@app.post("/products/search", response_model=ProductSearchResponse)
def search_products(filters: ProductSearchFilters, db: Session = Depends(get_db)) -> ProductSearchResponse:
    return SearchService(db).search(filters)


@app.get("/orders/{order_id}", response_model=OrderDetail)
def get_order(
    order_id: str,
    customer_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> OrderDetail:
    order = OrderService(db).get_order(order_id, customer_id=customer_id)
    if order is None:
        raise HTTPException(status_code=404, detail=f"Order '{order_id}' not found")
    return order


@app.get("/orders/{order_id}/return-eligibility", response_model=ReturnEligibility)
def check_return_eligibility(
    order_id: str,
    customer_id: str | None = Query(default=None),
    exchange_size: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> ReturnEligibility:
    eligibility = OrderService(db).evaluate_return(
        order_id,
        customer_id=customer_id,
        requested_exchange_size=exchange_size,
    )
    if eligibility is None:
        raise HTTPException(status_code=404, detail=f"Order '{order_id}' not found")
    return eligibility
