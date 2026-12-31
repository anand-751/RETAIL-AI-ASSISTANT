from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from config import get_settings

EMBEDDING_DIM = get_settings().embedding_dim


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


# Dialect-aware column types: full Postgres + pgvector indexing in prod,
# clean JSON/Text fallbacks when running on SQLite (e.g. unit tests).
TagListType = JSON().with_variant(ARRAY(Text), "postgresql")
SearchVectorType = Text().with_variant(TSVECTOR, "postgresql")
EmbeddingType = JSON().with_variant(Vector(EMBEDDING_DIM), "postgresql")


class Vendor(Base):
    __tablename__ = "vendors"

    vendor_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)

    products: Mapped[list["Product"]] = relationship(back_populates="vendor")
    policies: Mapped[list["ReturnPolicy"]] = relationship(back_populates="vendor")


class Product(Base):
    __tablename__ = "products"

    product_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.vendor_id"), nullable=False, index=True)
    price: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False, index=True)
    compare_at_price: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    is_sale: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    is_clearance: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    bestseller_score: Mapped[int] = mapped_column(Integer, nullable=False, default=0, index=True)
    tags: Mapped[list[str]] = mapped_column(TagListType, nullable=False, default=list)
    search_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    search_vector: Mapped[Any] = mapped_column(SearchVectorType, nullable=True)
    embedding: Mapped[Any] = mapped_column(EmbeddingType, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    vendor: Mapped["Vendor"] = relationship(back_populates="products")
    variants: Mapped[list["ProductVariant"]] = relationship(
        back_populates="product", cascade="all, delete-orphan"
    )
    orders: Mapped[list["Order"]] = relationship(back_populates="product")

    __table_args__ = (
        Index("ix_products_sale_price_score", "is_sale", "price", "bestseller_score"),
        Index(
            "ix_products_tags_gin",
            "tags",
            postgresql_using="gin",
        ),
        Index(
            "ix_products_search_vector_gin",
            "search_vector",
            postgresql_using="gin",
        ),
        Index(
            "ix_products_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class ProductVariant(Base):
    __tablename__ = "product_variants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(
        ForeignKey("products.product_id", ondelete="CASCADE"), nullable=False, index=True
    )
    size: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    stock_qty: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    product: Mapped["Product"] = relationship(back_populates="variants")

    __table_args__ = (
        UniqueConstraint("product_id", "size", name="uq_product_variant_size"),
        CheckConstraint("stock_qty >= 0", name="ck_variant_stock_nonnegative"),
        Index("ix_variants_size_stock", "size", "stock_qty", "product_id"),
    )


class ReturnPolicy(Base):
    __tablename__ = "return_policies"

    policy_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vendor_id: Mapped[int | None] = mapped_column(
        ForeignKey("vendors.vendor_id", ondelete="CASCADE"), nullable=True, index=True
    )
    item_type: Mapped[str] = mapped_column(
        String(32), nullable=False, index=True
    )  # "normal" | "sale" | "clearance"
    return_window_days: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    refund_type: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # "full_refund" | "store_credit" | "exchange_only" | "final_sale"
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")

    vendor: Mapped["Vendor | None"] = relationship(back_populates="policies")

    __table_args__ = (
        UniqueConstraint("vendor_id", "item_type", name="uq_policy_vendor_item_type"),
        # Enforce uniqueness for global policies (vendor_id IS NULL)
        Index(
            "uq_global_policy_item_type",
            "item_type",
            unique=True,
            postgresql_where=text("vendor_id IS NULL"),
            sqlite_where=text("vendor_id IS NULL"),
        ),
    )


class Order(Base):
    __tablename__ = "orders"

    order_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    product_id: Mapped[str] = mapped_column(
        ForeignKey("products.product_id"), nullable=False, index=True
    )
    size: Mapped[str] = mapped_column(String(32), nullable=False)
    order_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    price_paid: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="delivered")

    product: Mapped["Product"] = relationship(back_populates="orders")

    __table_args__ = (
        Index("ix_orders_customer_date", "customer_id", "order_date"),
    )


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    last_product_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", order_by="ChatMessage.created_at"
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("chat_sessions.session_id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # "user" | "assistant"
    route: Mapped[str | None] = mapped_column(String(16), nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    session: Mapped["ChatSession"] = relationship(back_populates="messages")
