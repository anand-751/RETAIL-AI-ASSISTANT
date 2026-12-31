from __future__ import annotations

from datetime import date

from sqlalchemy import and_, select
from sqlalchemy.orm import Session, joinedload

from db.models import Order, Product, ProductVariant, ReturnPolicy
from graph.schemas import OrderDetail, ReturnEligibility


def normalize_order_id(order_id: str) -> str:
    cleaned = order_id.strip().upper()
    if not cleaned.startswith("O"):
        cleaned = f"O{cleaned}"
    return cleaned


class OrderService:
    """Indexed order lookup and DB-backed return/exchange policy engine."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def get_order(self, order_id: str, customer_id: str | None = None) -> OrderDetail | None:
        oid = normalize_order_id(order_id)
        stmt = (
            select(Order)
            .options(joinedload(Order.product).joinedload(Product.vendor))
            .where(Order.order_id == oid)
        )
        if customer_id:
            stmt = stmt.where(Order.customer_id == customer_id)

        order = self.db.execute(stmt).scalar_one_or_none()
        if order is None:
            return None

        return OrderDetail(
            order_id=order.order_id,
            customer_id=order.customer_id,
            product_id=order.product_id,
            product_title=order.product.title,
            vendor=order.product.vendor.name,
            size=order.size,
            order_date=order.order_date,
            price_paid=float(order.price_paid),
            status=order.status,
        )

    def evaluate_return(
        self,
        order_id: str,
        *,
        customer_id: str | None = None,
        requested_exchange_size: str | None = None,
        as_of_date: date | None = None,
    ) -> ReturnEligibility | None:
        oid = normalize_order_id(order_id)
        stmt = (
            select(Order)
            .options(joinedload(Order.product).joinedload(Product.vendor))
            .where(Order.order_id == oid)
        )
        if customer_id:
            stmt = stmt.where(Order.customer_id == customer_id)

        order = self.db.execute(stmt).scalar_one_or_none()
        if order is None:
            return None

        product = order.product
        today = as_of_date or date.today()
        days_since = (today - order.order_date).days

        if product.is_clearance:
            item_type = "clearance"
        elif product.is_sale:
            item_type = "sale"
        else:
            item_type = "normal"

        # Resolution order:
        # 1) Vendor-specific policy for item_type
        # 2) Vendor-specific default policy (item_type == 'normal' override, e.g., Nocturne 21d / Aurelia Couture exchange-only)
        # 3) Global policy for item_type
        vendor_policy = self.db.execute(
            select(ReturnPolicy).where(
                and_(
                    ReturnPolicy.vendor_id == product.vendor_id,
                    ReturnPolicy.item_type == item_type,
                )
            )
        ).scalar_one_or_none()

        global_policy = self.db.execute(
            select(ReturnPolicy).where(
                and_(
                    ReturnPolicy.vendor_id.is_(None),
                    ReturnPolicy.item_type == item_type,
                )
            )
        ).scalar_one_or_none()

        policy = vendor_policy or global_policy
        if policy is None:
            raise RuntimeError(f"No return policy configured for item_type='{item_type}'")

        exchange_in_stock: bool | None = None
        if requested_exchange_size:
            variant = self.db.execute(
                select(ProductVariant).where(
                    and_(
                        ProductVariant.product_id == product.product_id,
                        ProductVariant.size == requested_exchange_size.strip().upper(),
                    )
                )
            ).scalar_one_or_none()
            exchange_in_stock = bool(variant and variant.stock_qty > 0)

        if item_type == "clearance" or policy.refund_type == "final_sale":
            eligible = False
            reason = (
                f"{product.title} was purchased as a clearance item and is final sale "
                f"(not eligible for return or exchange)."
            )
        elif days_since > policy.return_window_days:
            eligible = False
            reason = (
                f"Order {order.order_id} was placed {days_since} days ago, which exceeds "
                f"the {policy.return_window_days}-day return window for {item_type} items"
                f"{f' from {product.vendor.name}' if vendor_policy else ''}."
            )
        else:
            eligible = True
            refund_label = {
                "full_refund": f"a full refund of ${float(order.price_paid):.2f}",
                "store_credit": f"${float(order.price_paid):.2f} in store credit",
                "exchange_only": "an exchange only (no refunds)",
            }.get(policy.refund_type, policy.refund_type)
            reason = (
                f"Order {order.order_id} ({product.title}, {product.vendor.name}) was placed "
                f"{days_since} days ago — within the {policy.return_window_days}-day window. "
                f"It qualifies for {refund_label}."
            )
            if requested_exchange_size:
                if exchange_in_stock:
                    reason += f" Size {requested_exchange_size} is currently in stock for an exchange."
                else:
                    reason += f" Size {requested_exchange_size} is currently out of stock for an exchange."

        return ReturnEligibility(
            order_id=order.order_id,
            product_id=product.product_id,
            product_title=product.title,
            vendor=product.vendor.name,
            item_type=item_type,
            order_date=order.order_date,
            days_since_purchase=days_since,
            return_window_days=policy.return_window_days,
            eligible=eligible,
            refund_type=policy.refund_type,  # type: ignore[arg-type]
            policy_notes=policy.notes,
            exchange_in_stock=exchange_in_stock,
            reason=reason,
        )
