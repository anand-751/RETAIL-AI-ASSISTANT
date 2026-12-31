"""Idempotent ingestion script: migrates CSVs and policy rules into the normalized database."""

from __future__ import annotations

import argparse
import ast
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd
from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from db.models import Order, Product, ProductVariant, ReturnPolicy, Vendor
from db.session import SessionLocal, init_db
from services.embeddings import get_embedding_provider

ROOT_DIR = Path(__file__).resolve().parent.parent


def _parse_bool(val: object) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes"}


def _parse_stock(raw: object) -> dict[str, int]:
    if not raw or (isinstance(raw, float) and pd.isna(raw)):
        return {}
    try:
        parsed = ast.literal_eval(str(raw))
        return {str(k).strip().upper(): max(0, int(v)) for k, v in parsed.items()}
    except Exception:
        return {}


def _get_or_create_vendor(db: Session, name: str, cache: dict[str, Vendor]) -> Vendor:
    clean = name.strip()
    if clean in cache:
        return cache[clean]
    vendor = db.execute(select(Vendor).where(Vendor.name == clean)).scalar_one_or_none()
    if vendor is None:
        vendor = Vendor(name=clean)
        db.add(vendor)
        db.flush()
    cache[clean] = vendor
    return vendor


def seed_policies(db: Session, vendor_cache: dict[str, Vendor]) -> None:
    """Seed exact policy rules from policy.txt (global defaults + vendor exceptions)."""
    default_policies = [
        {
            "vendor_id": None,
            "item_type": "normal",
            "return_window_days": 14,
            "refund_type": "full_refund",
            "notes": "Returns accepted within 14 days of delivery for a full refund. Size exchanges allowed if stock available.",
        },
        {
            "vendor_id": None,
            "item_type": "sale",
            "return_window_days": 7,
            "refund_type": "store_credit",
            "notes": "Sale items returnable within 7 days for store credit only.",
        },
        {
            "vendor_id": None,
            "item_type": "clearance",
            "return_window_days": 0,
            "refund_type": "final_sale",
            "notes": "Final sale. Not eligible for return or exchange.",
        },
    ]

    aurelia = _get_or_create_vendor(db, "Aurelia Couture", vendor_cache)
    nocturne = _get_or_create_vendor(db, "Nocturne", vendor_cache)

    vendor_policies = [
        {
            "vendor_id": aurelia.vendor_id,
            "item_type": "normal",
            "return_window_days": 14,
            "refund_type": "exchange_only",
            "notes": "Aurelia Couture vendor exception: exchanges only, no refunds.",
        },
        {
            "vendor_id": nocturne.vendor_id,
            "item_type": "normal",
            "return_window_days": 21,
            "refund_type": "full_refund",
            "notes": "Nocturne vendor exception: extended return window of 21 days.",
        },
    ]

    for spec in default_policies + vendor_policies:
        if spec["vendor_id"] is None:
            existing = db.execute(
                select(ReturnPolicy).where(
                    and_(ReturnPolicy.vendor_id.is_(None), ReturnPolicy.item_type == spec["item_type"])
                )
            ).scalar_one_or_none()
        else:
            existing = db.execute(
                select(ReturnPolicy).where(
                    and_(
                        ReturnPolicy.vendor_id == spec["vendor_id"],
                        ReturnPolicy.item_type == spec["item_type"],
                    )
                )
            ).scalar_one_or_none()

        if existing is None:
            db.add(ReturnPolicy(**spec))
        else:
            existing.return_window_days = spec["return_window_days"]
            existing.refund_type = spec["refund_type"]
            existing.notes = spec["notes"]


def ingest_products(
    db: Session,
    csv_path: Path,
    vendor_cache: dict[str, Vendor],
    *,
    with_embeddings: bool = False,
) -> int:
    df = pd.read_csv(csv_path)
    is_pg = db.bind is not None and db.bind.dialect.name == "postgresql"
    embedder = get_embedding_provider() if with_embeddings else None
    texts_to_embed: list[str] = []
    products_to_embed: list[Product] = []

    for _, row in df.iterrows():
        pid = str(row["product_id"]).strip()
        vendor = _get_or_create_vendor(db, str(row["vendor"]), vendor_cache)
        tags = [t.strip().lower() for t in str(row.get("tags", "")).split(",") if t.strip()]
        search_text = f"{row['title']} {vendor.name} {' '.join(tags)}"

        product = db.get(Product, pid)
        if product is None:
            product = Product(product_id=pid)
            db.add(product)

        product.title = str(row["title"]).strip()
        product.vendor_id = vendor.vendor_id
        product.price = Decimal(str(row["price"]))
        product.compare_at_price = Decimal(str(row.get("compare_at_price", row["price"])))
        product.is_sale = _parse_bool(row.get("is_sale", False))
        product.is_clearance = _parse_bool(row.get("is_clearance", False))
        product.bestseller_score = int(row.get("bestseller_score", 0))
        product.tags = tags
        product.search_text = search_text

        if is_pg:
            product.search_vector = func.to_tsvector("english", search_text)

        stock_map = _parse_stock(row.get("stock_per_size"))
        sizes_raw = str(row.get("sizes_available", "")).replace("|", ",")
        all_sizes = {s.strip().upper() for s in sizes_raw.split(",") if s.strip()} | set(stock_map.keys())

        existing_variants = {
            v.size: v
            for v in db.execute(select(ProductVariant).where(ProductVariant.product_id == pid)).scalars().all()
        }
        for size in sorted(all_sizes):
            qty = stock_map.get(size, 0)
            if size in existing_variants:
                existing_variants[size].stock_qty = qty
            else:
                db.add(ProductVariant(product_id=pid, size=size, stock_qty=qty))

        if embedder is not None:
            texts_to_embed.append(search_text)
            products_to_embed.append(product)

    if embedder is not None and texts_to_embed:
        batch_size = 64
        for i in range(0, len(texts_to_embed), batch_size):
            vecs = embedder.embed_documents(texts_to_embed[i : i + batch_size])
            if vecs:
                for prod, vec in zip(products_to_embed[i : i + batch_size], vecs):
                    prod.embedding = vec

    return len(df)


def ingest_orders(db: Session, csv_path: Path) -> int:
    df = pd.read_csv(csv_path)
    count = 0
    for _, row in df.iterrows():
        oid = str(row["order_id"]).strip().upper()
        order = db.get(Order, oid)
        if order is None:
            order = Order(order_id=oid)
            db.add(order)

        order.customer_id = str(row["customer_id"]).strip().upper()
        order.product_id = str(row["product_id"]).strip()
        order.size = str(row["size"]).strip().upper()
        order.order_date = datetime.strptime(str(row["order_date"]).strip(), "%Y-%m-%d").date()
        order.price_paid = Decimal(str(row["price_paid"]))
        order.status = "delivered"
        count += 1
    return count


def run_ingestion(
    db: Session,
    *,
    products_csv: Path | None = None,
    orders_csv: Path | None = None,
    with_embeddings: bool = False,
) -> dict[str, int]:
    vendor_cache: dict[str, Vendor] = {}
    p_count = ingest_products(
        db, products_csv or ROOT_DIR / "product_inventory.csv", vendor_cache, with_embeddings=with_embeddings
    )
    db.flush()
    seed_policies(db, vendor_cache)
    o_count = ingest_orders(db, orders_csv or ROOT_DIR / "orders.csv")
    db.commit()
    return {"products": p_count, "orders": o_count, "vendors": len(vendor_cache)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest CSV inventory/orders and policies into the DB.")
    parser.add_argument("--with-embeddings", action="store_true", help="Compute embeddings for products.")
    args = parser.parse_args()

    init_db()
    with SessionLocal() as db:
        stats = run_ingestion(db, with_embeddings=args.with_embeddings)
    print(f"Ingestion complete: {stats}")


if __name__ == "__main__":
    main()
