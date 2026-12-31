from __future__ import annotations

import re
from typing import Any

from sqlalchemy import Select, and_, exists, func, or_, select
from sqlalchemy.orm import Session, joinedload

from config import get_settings
from db.models import Product, ProductVariant, Vendor
from graph.schemas import ProductResult, ProductSearchFilters, ProductSearchResponse
from services.cache import CacheClient
from services.embeddings import EmbeddingProvider, get_embedding_provider

# Synonym expansion for natural-language retail queries
TAG_SYNONYMS = {
    "elegant": "evening",
    "wedding": "bridal",
    "party": "cocktail",
    "long sleeve": "sleeve",
    "sleeves": "sleeve",
    "shimmer": "sparkle",
    "sparkly": "sparkle",
    "simple": "minimal",
}


def parse_filters_fallback(query: str, known_tags: set[str] | None = None, limit: int = 5) -> ProductSearchFilters:
    """Fast deterministic fallback parser when LLM structured output is unavailable."""
    q = query.lower()

    max_price: float | None = None
    m_max = re.search(r"(?:under|below|max|<=|<)\s*\$?\s*(\d+(?:\.\d+)?)", q)
    if m_max:
        max_price = float(m_max.group(1))

    min_price: float | None = None
    m_min = re.search(r"(?:over|above|min|>=|>)\s*\$?\s*(\d+(?:\.\d+)?)", q)
    if m_min:
        min_price = float(m_min.group(1))

    size: str | None = None
    m_size = re.search(r"\bsize\s*([a-z0-9]+)\b", q)
    if m_size:
        size = m_size.group(1).upper()

    on_sale = True if re.search(r"\b(?:sale|discount|discounted|deal)\b", q) else None

    default_tags = {
        "cocktail", "lace", "flowy", "evening", "modest", "bridal",
        "prom", "sleeve", "minimal", "sparkle", "fitted", "quinceanera",
    }
    tag_vocab = known_tags or default_tags
    matched_tags: list[str] = []

    for phrase, target in TAG_SYNONYMS.items():
        if phrase in q and target in tag_vocab and target not in matched_tags:
            matched_tags.append(target)

    for tag in sorted(tag_vocab):
        if re.search(rf"\b{re.escape(tag)}\b", q) and tag not in matched_tags:
            matched_tags.append(tag)

    return ProductSearchFilters(
        semantic_query=query.strip(),
        max_price=max_price,
        min_price=min_price,
        size=size,
        tags=matched_tags,
        on_sale=on_sale,
        limit=limit,
    )


def _to_product_result(product: Product, score: float | None = None) -> ProductResult:
    available_sizes = sorted(
        (v.size for v in product.variants if v.stock_qty > 0),
        key=lambda s: (0, int(s)) if s.isdigit() else (1, s),
    )
    return ProductResult(
        product_id=product.product_id,
        title=product.title,
        vendor=product.vendor.name,
        price=float(product.price),
        compare_at_price=float(product.compare_at_price),
        is_sale=product.is_sale,
        is_clearance=product.is_clearance,
        bestseller_score=product.bestseller_score,
        tags=list(product.tags or []),
        available_sizes=available_sizes,
        score=round(score, 4) if score is not None else None,
    )


def _apply_filters(
    stmt: Select[Any],
    filters: ProductSearchFilters,
    *,
    is_postgres: bool,
    include_price: bool = True,
) -> Select[Any]:
    conditions = []

    if include_price:
        if filters.max_price is not None:
            conditions.append(Product.price <= filters.max_price)
        if filters.min_price is not None:
            conditions.append(Product.price >= filters.min_price)

    if filters.on_sale is True:
        conditions.append(Product.is_sale.is_(True))

    if filters.vendor:
        conditions.append(func.lower(Vendor.name) == filters.vendor.strip().lower())

    if filters.size:
        size_val = filters.size.strip().upper()
        in_stock_exists = exists(
            select(1).where(
                and_(
                    ProductVariant.product_id == Product.product_id,
                    func.upper(ProductVariant.size) == size_val,
                    ProductVariant.stock_qty > 0,
                )
            )
        )
        conditions.append(in_stock_exists)

    if filters.tags:
        clean_tags = [t.strip().lower() for t in filters.tags if t.strip()]
        if clean_tags:
            if is_postgres:
                # Uses GIN index on products.tags
                conditions.append(Product.tags.contains(clean_tags))
            else:
                for tag in clean_tags:
                    conditions.append(func.lower(Product.search_text).contains(tag))

    if conditions:
        stmt = stmt.where(*conditions)
    return stmt


class SearchService:
    """Scalable hybrid product search backed by PostgreSQL + pgvector (+ Redis cache)."""

    def __init__(
        self,
        db: Session,
        cache: CacheClient | None = None,
        embeddings: EmbeddingProvider | None = None,
    ) -> None:
        self.db = db
        self.cache = cache or CacheClient()
        self.embeddings = embeddings
        self.settings = get_settings()

    @property
    def _is_postgres(self) -> bool:
        return self.db.bind is not None and self.db.bind.dialect.name == "postgresql"

    def _get_embeddings(self) -> EmbeddingProvider:
        if self.embeddings is None:
            self.embeddings = get_embedding_provider()
        return self.embeddings

    def search(self, filters: ProductSearchFilters) -> ProductSearchResponse:
        limit = min(max(filters.limit, 1), self.settings.max_search_limit)
        filters = filters.model_copy(update={"limit": limit})

        cache_key = self.cache.make_key("search", filters.model_dump())
        cached_payload = self.cache.get_json(cache_key)
        if cached_payload is not None:
            cached_payload["cached"] = True
            return ProductSearchResponse.model_validate(cached_payload)

        query_vec: list[float] | None = None
        if self._is_postgres and filters.semantic_query:
            query_vec = self._get_embeddings().embed_query(filters.semantic_query)

        rows = self._execute_search(filters, query_vec=query_vec, include_price=True)
        relaxed_price = False
        lowest_matching_price: float | None = None

        # Automatic price relaxation: keep all non-price constraints, widen price cap
        if not rows and filters.max_price is not None:
            lowest_stmt = _apply_filters(
                select(func.min(Product.price)).join(Vendor, Product.vendor_id == Vendor.vendor_id),
                filters,
                is_postgres=self._is_postgres,
                include_price=False,
            )
            min_price_val = self.db.execute(lowest_stmt).scalar()
            if min_price_val is not None:
                relaxed_price = True
                lowest_matching_price = float(min_price_val)
                rows = self._execute_search(filters, query_vec=query_vec, include_price=False)

        response = ProductSearchResponse(
            results=[_to_product_result(prod, score) for prod, score in rows],
            relaxed_price=relaxed_price,
            lowest_matching_price=lowest_matching_price,
            applied_filters=filters,
            cached=False,
        )

        self.cache.set_json(cache_key, response.model_dump(mode="json"))
        return response

    def _execute_search(
        self,
        filters: ProductSearchFilters,
        *,
        query_vec: list[float] | None,
        include_price: bool,
    ) -> list[tuple[Product, float | None]]:
        if self._is_postgres and query_vec is not None:
            # Hybrid ranking: 60% cosine similarity + 25% full-text rank + 15% normalized popularity
            vec_sim = (1 - Product.embedding.cosine_distance(query_vec)).label("vec_sim")
            ts_query = func.plainto_tsquery("english", filters.semantic_query or "")
            text_rank = func.coalesce(func.ts_rank(Product.search_vector, ts_query), 0.0)
            pop_score = Product.bestseller_score / 100.0
            hybrid_score = (0.60 * func.coalesce(vec_sim, 0.0) + 0.25 * text_rank + 0.15 * pop_score).label(
                "hybrid_score"
            )

            stmt = (
                select(Product, hybrid_score)
                .join(Vendor, Product.vendor_id == Vendor.vendor_id)
                .options(joinedload(Product.vendor), joinedload(Product.variants))
            )
            stmt = _apply_filters(stmt, filters, is_postgres=True, include_price=include_price)
            stmt = stmt.order_by(hybrid_score.desc(), Product.bestseller_score.desc()).limit(filters.limit)
            rows = self.db.execute(stmt).unique().all()
            return [(prod, float(score)) for prod, score in rows]

        # Postgres full-text / structured fallback (or SQLite for local tests)
        stmt = (
            select(Product)
            .join(Vendor, Product.vendor_id == Vendor.vendor_id)
            .options(joinedload(Product.vendor), joinedload(Product.variants))
        )
        stmt = _apply_filters(stmt, filters, is_postgres=self._is_postgres, include_price=include_price)

        if self._is_postgres and filters.semantic_query and not filters.tags:
            ts_query = func.plainto_tsquery("english", filters.semantic_query)
            text_match = Product.search_vector.op("@@")(ts_query)
            stmt = stmt.where(
                or_(
                    text_match,
                    func.lower(Product.title).contains(filters.semantic_query.lower()),
                )
            )
            stmt = stmt.order_by(func.ts_rank(Product.search_vector, ts_query).desc(), Product.bestseller_score.desc())
        else:
            if not include_price:
                # When relaxing price cap, put genuinely lowest-priced matching items first
                stmt = stmt.order_by(Product.price.asc(), Product.bestseller_score.desc())
            else:
                stmt = stmt.order_by(Product.bestseller_score.desc(), Product.price.asc())

        stmt = stmt.limit(filters.limit)
        products = self.db.execute(stmt).unique().scalars().all()
        return [(prod, float(prod.bestseller_score) / 100.0) for prod in products]

    def get_known_tags(self) -> set[str]:
        if self._is_postgres:
            rows = self.db.execute(select(func.distinct(func.unnest(Product.tags)))).scalars().all()
            return {str(r).lower() for r in rows if r}
        tags: set[str] = set()
        for tag_list in self.db.execute(select(Product.tags)).scalars().all():
            if isinstance(tag_list, list):
                tags.update(str(t).lower() for t in tag_list)
        return tags
