"""Synthetic bulk data generator & latency benchmark to test catalog scale."""

from __future__ import annotations

import argparse
import random
import time
from datetime import date, timedelta
from decimal import Decimal

from sqlalchemy import func, select

from db.models import Order, Product, ProductVariant, Vendor
from db.session import SessionLocal, init_db
from graph.schemas import ProductSearchFilters
from services.search_service import SearchService

VENDORS = ["Silk Avenue", "Velour House", "Aurelia Couture", "Lumiere", "Eden Atelier", "Nocturne", "Maison Belle", "Atelier Noir"]
TAGS = ["cocktail", "lace", "flowy", "evening", "modest", "bridal", "prom", "sleeve", "minimal", "sparkle", "fitted", "quinceanera"]
SIZES = ["2", "4", "6", "8", "10", "12", "14", "16"]


def seed_bulk(num_products: int, num_orders: int, batch_size: int = 1000) -> None:
    init_db()
    is_pg = False
    rng = random.Random(42)

    with SessionLocal() as db:
        is_pg = db.bind is not None and db.bind.dialect.name == "postgresql"

        # Ensure vendors exist
        vendors: list[Vendor] = []
        for name in VENDORS:
            v = db.execute(select(Vendor).where(Vendor.name == name)).scalar_one_or_none()
            if v is None:
                v = Vendor(name=name)
                db.add(v)
                db.flush()
            vendors.append(v)
        db.commit()

        t0 = time.perf_counter()
        print(f"Seeding {num_products:,} products in batches of {batch_size:,}...")
        for start in range(1, num_products + 1, batch_size):
            end = min(start + batch_size, num_products + 1)
            prod_batch: list[Product] = []
            var_batch: list[ProductVariant] = []

            for i in range(start, end):
                pid = f"PB{i:06d}"
                v = rng.choice(vendors)
                tags = rng.sample(TAGS, k=3)
                price = Decimal(rng.randint(65, 550))
                is_sale = rng.random() < 0.35
                is_clearance = is_sale and rng.random() < 0.2
                compare_at = price + Decimal(rng.choice([20, 40, 60])) if is_sale else price
                title = f"{v.name} Collection {i}"
                search_text = f"{title} {v.name} {' '.join(tags)}"

                prod = Product(
                    product_id=pid,
                    title=title,
                    vendor_id=v.vendor_id,
                    price=price,
                    compare_at_price=compare_at,
                    is_sale=is_sale,
                    is_clearance=is_clearance,
                    bestseller_score=rng.randint(1, 100),
                    tags=tags,
                    search_text=search_text,
                    search_vector=func.to_tsvector("english", search_text) if is_pg else None,
                )
                prod_batch.append(prod)

                for sz in rng.sample(SIZES, k=rng.randint(3, 6)):
                    var_batch.append(ProductVariant(product_id=pid, size=sz, stock_qty=rng.randint(0, 25)))

            db.bulk_save_objects(prod_batch)
            db.flush()
            db.bulk_save_objects(var_batch)
            db.commit()

        t1 = time.perf_counter()
        print(f"Seeded {num_products:,} products in {t1 - t0:.2f}s")

        print(f"Seeding {num_orders:,} orders...")
        today = date.today()
        for start in range(1, num_orders + 1, batch_size):
            end = min(start + batch_size, num_orders + 1)
            ord_batch = [
                Order(
                    order_id=f"OB{i:06d}",
                    customer_id=f"C{rng.randint(1, 5000):04d}",
                    product_id=f"PB{rng.randint(1, num_products):06d}",
                    size=rng.choice(SIZES),
                    order_date=today - timedelta(days=rng.randint(0, 60)),
                    price_paid=Decimal(rng.randint(65, 550)),
                    status="delivered",
                )
                for i in range(start, end)
            ]
            db.bulk_save_objects(ord_batch)
            db.commit()

        t2 = time.perf_counter()
        print(f"Seeded {num_orders:,} orders in {t2 - t1:.2f}s")

        # Quick indexed search latency benchmark
        svc = SearchService(db)
        filters = ProductSearchFilters(tags=["lace", "cocktail"], max_price=200, size="8", on_sale=True, limit=5)
        q0 = time.perf_counter()
        resp = svc.search(filters)
        q1 = time.perf_counter()
        print(f"Benchmark query returned {len(resp.results)} rows in {(q1 - q0) * 1000:.1f} ms (relaxed={resp.relaxed_price})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed bulk synthetic products/orders and benchmark search.")
    parser.add_argument("--products", type=int, default=10_000, help="Number of synthetic products to create.")
    parser.add_argument("--orders", type=int, default=10_000, help="Number of synthetic orders to create.")
    parser.add_argument("--batch-size", type=int, default=1_000)
    args = parser.parse_args()
    seed_bulk(args.products, args.orders, args.batch_size)


if __name__ == "__main__":
    main()
