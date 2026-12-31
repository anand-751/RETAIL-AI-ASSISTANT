from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.models import Base, Order, Product, ProductVariant, ReturnPolicy, Vendor
from graph.schemas import ProductSearchFilters
from graph.workflow import run_chat_turn
from scripts.ingest_data import run_ingestion
from services.order_service import OrderService
from services.search_service import SearchService, parse_filters_fallback


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = Session()
    try:
        run_ingestion(session, with_embeddings=False)
        yield session
    finally:
        session.close()
        engine.dispose()


def test_ingestion_populates_normalized_tables(db_session):
    assert db_session.query(Product).count() == 100
    assert db_session.query(Order).count() == 100
    assert db_session.query(ProductVariant).count() > 100
    assert db_session.query(ReturnPolicy).count() == 5


def test_search_filters_and_price_relaxation(db_session):
    svc = SearchService(db_session)

    # Known matching query from product_inventory.csv: P0004 (Lumiere Style 4, modest,lace,cocktail, $120, sale, size 8 stock=5)
    resp = svc.search(
        ProductSearchFilters(tags=["modest", "lace"], max_price=150, size="8", on_sale=True, limit=5)
    )
    assert resp.relaxed_price is False
    assert any(p.product_id == "P0004" for p in resp.results)
    assert all(p.price <= 150 for p in resp.results)

    # Impossible price cap triggers automatic price relaxation
    relaxed = svc.search(
        ProductSearchFilters(tags=["modest", "lace"], max_price=10, size="8", on_sale=True, limit=5)
    )
    assert relaxed.relaxed_price is True
    assert relaxed.lowest_matching_price is not None
    assert len(relaxed.results) >= 1


def test_parse_filters_fallback():
    f = parse_filters_fallback("Show me elegant lace dresses on sale under $200 in size 8")
    assert f.max_price == 200.0
    assert f.size == "8"
    assert f.on_sale is True
    assert "lace" in f.tags
    assert "evening" in f.tags  # synonym for "elegant"


def test_return_policy_global_and_vendor_exceptions(db_session):
    today = date.today()
    svc = OrderService(db_session)

    # Helper to add test order for a specific vendor/item_type
    def make_order(oid: str, pid: str, days_ago: int) -> str:
        db_session.add(
            Order(
                order_id=oid,
                customer_id="C999",
                product_id=pid,
                size="8",
                order_date=today - timedelta(days=days_ago),
                price_paid=Decimal("150.00"),
                status="delivered",
            )
        )
        db_session.commit()
        return oid

    # P0001: Silk Avenue, normal item -> 14-day full refund
    r1 = svc.evaluate_return(make_order("OT001", "P0001", 10), as_of_date=today)
    assert r1 is not None and r1.eligible is True and r1.refund_type == "full_refund"

    r1_late = svc.evaluate_return(make_order("OT002", "P0001", 16), as_of_date=today)
    assert r1_late is not None and r1_late.eligible is False and r1_late.return_window_days == 14

    # P0004: Lumiere, sale item -> 7-day store credit
    r_sale_ok = svc.evaluate_return(make_order("OT003", "P0004", 5), as_of_date=today)
    assert r_sale_ok is not None and r_sale_ok.eligible is True and r_sale_ok.refund_type == "store_credit"

    r_sale_late = svc.evaluate_return(make_order("OT004", "P0004", 10), as_of_date=today)
    assert r_sale_late is not None and r_sale_late.eligible is False and r_sale_late.return_window_days == 7

    # P0002: Velour House, clearance -> final sale
    r_clear = svc.evaluate_return(make_order("OT005", "P0002", 1), as_of_date=today)
    assert r_clear is not None and r_clear.eligible is False and r_clear.refund_type == "final_sale"

    # Vendor exceptions: Aurelia Couture (exchange only) & Nocturne (21-day window)
    aurelia = db_session.query(Vendor).filter_by(name="Aurelia Couture").one()
    nocturne = db_session.query(Vendor).filter_by(name="Nocturne").one()

    db_session.add(
        Product(
            product_id="PAURELIA",
            title="Aurelia Normal Dress",
            vendor_id=aurelia.vendor_id,
            price=Decimal("250.00"),
            compare_at_price=Decimal("250.00"),
            is_sale=False,
            is_clearance=False,
            bestseller_score=90,
            tags=["evening"],
            search_text="Aurelia Normal Dress evening",
        )
    )
    db_session.add(ProductVariant(product_id="PAURELIA", size="10", stock_qty=3))
    db_session.add(
        Product(
            product_id="PNOCTURNE",
            title="Nocturne Normal Dress",
            vendor_id=nocturne.vendor_id,
            price=Decimal("220.00"),
            compare_at_price=Decimal("220.00"),
            is_sale=False,
            is_clearance=False,
            bestseller_score=85,
            tags=["evening"],
            search_text="Nocturne Normal Dress evening",
        )
    )
    db_session.commit()

    r_aurelia = svc.evaluate_return(
        make_order("OT006", "PAURELIA", 5), requested_exchange_size="10", as_of_date=today
    )
    assert r_aurelia is not None
    assert r_aurelia.eligible is True
    assert r_aurelia.refund_type == "exchange_only"
    assert r_aurelia.exchange_in_stock is True

    r_nocturne = svc.evaluate_return(make_order("OT007", "PNOCTURNE", 18), as_of_date=today)
    assert r_nocturne is not None
    assert r_nocturne.eligible is True
    assert r_nocturne.return_window_days == 21


def test_langgraph_workflow_routes_end_to_end(db_session):
    shop = run_chat_turn(
        db_session,
        session_id="test-sess-1",
        message="Show me lace dresses under $200 in size 8 on sale",
    )
    assert shop.route == "SHOPPING"
    assert len(shop.products) >= 1

    support = run_chat_turn(
        db_session,
        session_id="test-sess-1",
        message="Can I return order O0001?",
    )
    assert support.route == "SUPPORT"
    assert support.return_eligibility is not None
    assert support.return_eligibility.order_id == "O0001"

    general = run_chat_turn(
        db_session,
        session_id="test-sess-1",
        message="hello there!",
    )
    assert general.route == "GENERAL"


def test_guardrails_catch_price_and_policy_hallucinations(db_session):
    from graph.schemas import ProductResult, ReturnEligibility
    from services.guardrails import verify_shopper_reply, verify_support_reply

    fake_product = ProductResult(
        product_id="P1",
        title="Real Dress",
        vendor="Silk Avenue",
        price=82.0,
        compare_at_price=100.0,
        is_sale=True,
        is_clearance=False,
        bestseller_score=99,
        tags=["lace"],
        available_sizes=["8"],
    )

    # Hallucinated lowest price claim (claims $82 is lowest when true lowest is $77)
    bad = verify_shopper_reply(
        "The lowest-priced option is Real Dress at $82.00.",
        [fake_product],
        max_price=20.0,
        relaxed_price=True,
        lowest_matching_price=77.0,
    )
    assert bad.passed is False

    # Unverified price not in DB results
    bad_price = verify_shopper_reply("I recommend Real Dress for $49.00.", [fake_product])
    assert bad_price.passed is False

    # Policy contradiction
    elig = ReturnEligibility(
        order_id="O1",
        product_id="P1",
        product_title="Real Dress",
        vendor="Silk Avenue",
        item_type="clearance",
        order_date=date.today(),
        days_since_purchase=1,
        return_window_days=0,
        eligible=False,
        refund_type="final_sale",
        policy_notes="Final sale",
        reason="Final sale",
    )
    bad_support = verify_support_reply("Your order qualifies for a full refund.", elig)
    assert bad_support.passed is False
