# Retail AI Assistant (Scalable Multi-Agent System)

A production-ready, **multi-agent retail AI assistant** built with **LangGraph**, **Google Gemini**, **FastAPI**, **SQLAlchemy 2.0**, **PostgreSQL + `pgvector`**, and **Redis**. It combines natural-language shopping recommendations with deterministic customer support and return-policy enforcement — protected by post-generation grounding guardrails for zero hallucinations.

---

## Key Features

- **LangGraph Multi-Agent Orchestration:** Typed state graph routing queries across specialized `router`, `SHOPPING`, `SUPPORT`, and `GENERAL` nodes with per-session persistence in `chat_sessions` / `chat_messages` (no global mutable state).
- **Scalable Database Schema:** Normalized relational design (`vendors`, `products`, `product_variants`, `return_policies`, `orders`, `chat_sessions`, `chat_messages`) ready for large product catalogs and high-volume orders.
  - **PostgreSQL + `pgvector`:** GIN indexes on `tags` and `search_vector` (`tsvector`), plus HNSW index on `embedding` (`vector`).
  - **Local SQLite Mode:** Automatic dialect-aware fallback for zero-setup local testing and fast unit tests.
- **Hybrid Product Search & Price Relaxation:** Structured Pydantic filter parsing (price range, size & live variant stock, style tags + synonym expansion, sale status, vendor), hybrid ranking (`pgvector` cosine similarity + full-text rank + bestseller score), Redis caching, and automatic price relaxation sorted by `price ASC, bestseller_score DESC`.
- **DB-Backed Return & Exchange Policy Engine:** Evaluates exact rules from `policy.txt` including vendor exceptions:
  - **Normal items:** 14-day window, full refund.
  - **Sale items:** 7-day window, store credit only.
  - **Clearance items:** Final sale (0-day window, no return or exchange).
  - **Aurelia Couture exception:** Exchanges only (no refunds).
  - **Nocturne exception:** Extended 21-day return window.
  - **Size exchanges:** Checks live per-size inventory in `product_variants`.
- **Post-Generation Grounding Guardrails:**
  - `verify_shopper_reply()` checks that mentioned product titles exist in retrieved DB results, every `$price` is verified against allowed facts, and `"lowest"` claims match the true `lowest_matching_price`.
  - `verify_support_reply()` blocks policy contradictions (e.g., promising a full refund for clearance or exchange-only items).
  - Automatically falls back to deterministic, 100%-faithful formatting if any check fails.
- **Dual Interfaces:** REST API via **FastAPI** (with interactive Swagger UI at `/docs`) and interactive **CLI** (`agent.py`).

---

## Architecture

```mermaid
flowchart LR
    U[Web / CLI / API Client] --> API[FastAPI / CLI]
    API --> G[LangGraph StateGraph]
    G --> R[Router Node]
    R -->|SHOPPING| S[Shopper Node]
    R -->|SUPPORT| SUP[Support Node]
    R -->|GENERAL| GEN[General Node]
    S --> HS[Hybrid Search Service]
    HS --> PG[(PostgreSQL + pgvector / SQLite)]
    HS --> RD[(Redis Cache)]
    S --> GR[Grounding Guardrails]
    SUP --> OS[Order & Policy Service]
    OS --> PG
    SUP --> GR
```

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **Agent Orchestration** | LangGraph, LangChain Core |
| **LLM & Embeddings** | Google Gemini (`gemini-2.5-flash` / `gemini-3.5-flash-lite`) via `langchain-google-genai`; configurable embeddings (`gemini`, `local`, `none`) |
| **API & Validation** | FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| **Database & Vector Search** | SQLAlchemy 2.0, PostgreSQL 16 + `pgvector`, psycopg 3 (SQLite fallback for local dev/tests) |
| **Caching** | Redis 7 (graceful no-op fallback if unavailable) |
| **Testing** | pytest, httpx |

---

## Project Structure

```text
├── api/
│   └── main.py              # FastAPI endpoints (/health, /chat, /products/search, /orders/*)
├── db/
│   ├── models.py            # SQLAlchemy 2.0 ORM schema (Postgres + pgvector + SQLite fallback)
│   └── session.py           # Engine, SessionLocal, init_db(), get_db()
├── graph/
│   ├── schemas.py           # Pydantic request/response/filter/eligibility schemas
│   └── workflow.py          # LangGraph StateGraph (router, shopper, support, general)
├── services/
│   ├── cache.py             # Redis caching wrapper with graceful fallback
│   ├── embeddings.py        # Configurable embedding provider (gemini | local | none)
│   ├── guardrails.py        # Post-generation faithfulness & policy guardrails
│   ├── order_service.py     # Order lookup & DB-backed return/exchange policy engine
│   └── search_service.py    # Hybrid pgvector + full-text + structured SQL search
├── scripts/
│   ├── ingest_data.py       # Idempotent CSV + policy loader
│   └── seed_bulk.py         # Synthetic bulk generator & latency benchmark
├── tests/
│   └── test_services.py     # Automated pytest test suite
├── agent.py                 # Interactive CLI entrypoint
├── config.py                # Environment settings loader
├── docker-compose.yml       # PostgreSQL (pgvector) + Redis services
├── pyproject.toml           # pytest config
└── requirements.txt         # Python dependencies
```

---

## Setup & Running

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Add your `GOOGLE_API_KEY` to `.env` (and optionally set `GEMINI_MODEL`, e.g., `gemini-2.5-flash`).

### 2A. Option A — Quick Local Run (SQLite, no Docker required)
In `.env`:
```env
DATABASE_URL=sqlite:///./retail_ai.db
EMBEDDING_PROVIDER=none
```
Ingest data and optionally seed 10,000 synthetic products & orders:
```bash
.venv/bin/python -m scripts.ingest_data
.venv/bin/python -m scripts.seed_bulk --products 10000 --orders 10000
```

### 2B. Option B — Production Scale (PostgreSQL + `pgvector` + Redis)
Make sure Docker Desktop is running, and keep the Postgres `DATABASE_URL` in `.env`:
```bash
docker compose up -d
.venv/bin/python -m scripts.ingest_data --with-embeddings
.venv/bin/python -m scripts.seed_bulk --products 50000 --orders 50000
```

### 3. Run the API Server or CLI
**FastAPI server:**
```bash
.venv/bin/uvicorn api.main:app --reload
```
Open **http://127.0.0.1:8000/docs** for interactive Swagger UI.

**Interactive CLI:**
```bash
.venv/bin/python agent.py
```

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Verifies database connectivity |
| `POST` | `/chat` | Multi-agent chat turn (`session_id`, `message`, optional `customer_id`) |
| `POST` | `/products/search` | Direct structured/hybrid product search with filters & price relaxation |
| `GET` | `/orders/{order_id}` | Retrieve order details |
| `GET` | `/orders/{order_id}/return-eligibility` | Deterministic return/exchange policy evaluation (optional `?exchange_size=10`) |

Example `POST /products/search` payload:
```json
{
  "tags": ["cocktail", "lace"],
  "max_price": 200,
  "size": "8",
  "on_sale": true,
  "limit": 5
}
```

---

## Test Cases & Evaluation

### Automated Unit & Integration Tests (`pytest`)
Run the test suite:
```bash
.venv/bin/pytest -v
```

| Test Case | What It Verifies | Status |
| --- | --- | --- |
| `test_ingestion_populates_normalized_tables` | Migrates 100 products, 100 orders, normalized size variants, and 5 policy rows (3 global + 2 vendor overrides) | Passed |
| `test_search_filters_and_price_relaxation` | Hard filtering by tags, max price, size, stock, and sale; automatic price relaxation when cap has 0 matches | Passed |
| `test_parse_filters_fallback` | Extracts price, size, sale flag, tags, and synonym (`elegant` → `evening`) | Passed |
| `test_return_policy_global_and_vendor_exceptions` | Normal (14d full refund), sale (7d store credit), clearance (final sale), **Aurelia Couture** (exchange only + live stock check), **Nocturne** (21d window) | Passed |
| `test_langgraph_workflow_routes_end_to_end` | End-to-end LangGraph routing for `SHOPPING`, `SUPPORT`, and `GENERAL` + session persistence | Passed |
| `test_guardrails_catch_price_and_policy_hallucinations` | Rejects wrong `"lowest"` price claims, unverified prices, and return-policy contradictions | Passed |

### Scale Benchmark (Local SQLite, 10k Catalog)
- Seeded **10,000 products** in **1.00s** (batched inserts)
- Seeded **10,000 orders** in **0.21s**
- Filtered multi-constraint query returned top 5 matches in **70.8 ms**

### Manual Prompt Test Cases & LLM-as-a-Judge Scores (Live `gemini-3.5-flash-lite`)

| Route | Prompt | Expected Behavior | Score |
| --- | --- | --- | --- |
| `SHOPPING` | `Show me lace dresses under $200 in size 8 on sale` | Matches `lace`, `size 8`, `on_sale`, `<= $200`, sorted by popularity | **10 / 10** |
| `SHOPPING` | `Recommend an elegant dress under $300 in size 10` | Maps `elegant` → `evening`, respects budget & size 10 stock | **10 / 10** |
| `SHOPPING` | `Show me modest lace dresses under $20 in size 8 on sale` | Relaxes price cap, states true lowest price (`$77.00`), recommends `$77.00` match (`Eden Atelier Collection 7205`) | **10 / 10** |
| `SHOPPING` | `Do you have any bridal sparkle dresses in size 6?` | Matches `bridal` + `sparkle` with size 6 in stock | **10 / 10** |
| `SUPPORT` | `Can I return order O0001?` | Identifies sale item (`Lumiere Style 15`), enforces 7-day window & exact days elapsed | **10 / 10** |
| `SUPPORT` | `Can I exchange order O0003 for size 10?` | Identifies clearance item (`Velour House Style 18`), denies return & exchange as final sale | **9.5 / 10** |

---

## License
MIT
