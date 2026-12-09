# ADR 0002: Database engine and PostgreSQL schema

- **Date:** 2026-12-09
- **Status:** Accepted
- **Ticket:** CHURN-27 (T-2)
- **Author:** Qasim
- **Reviewer:** Tech Lead

## Context

TuneLoop's churn prediction pipeline runs as an offline weekly batch job (`T-3`) and serves results through a read-only FastAPI backend (`T-4`) to a Next.js retention dashboard (`T-6`). We need a persistent database to store:
1. Weekly scoring run audit records (`scoring_runs`).
2. Per-user churn predictions and top-3 SHAP reasons (`churn_predictions`).
3. Synthetic customer contact details (`customers`), since the KKBox dataset contains only anonymized `msno` IDs without names, emails, or phone numbers.

All data must stay internal (no external managed DBs or third-party services).

## Options considered

### Option A: PostgreSQL 16 (Selected)
- **Pros:**
  - Enforces relational integrity (`FOREIGN KEY`, `CHECK`, `UNIQUE`, partial unique indexes such as `WHERE status = 'running'`) at the database level.
  - Native `JSONB` stores structured 3-item `top_reasons` cleanly without extra join tables.
  - Partial composite indexes (`WHERE is_high_risk = TRUE`) keep the dashboard's top-500 query fast.
  - Safe concurrent access between the weekly batch writer (`T-3`) and FastAPI reader (`T-4`) across separate Docker containers (`T-5`).
- **Cons:**
  - Slightly heavier setup than SQLite (requires a Postgres container locally and in CI).

### Option B: SQLite
- **Pros:** Zero-config single file; easy to start locally.
- **Cons:**
  - Single-writer file lock makes concurrent access across separate `ml` and `api` containers fragile.
  - Weak type enforcement and no native `JSONB` indexing.

### Option C: NoSQL (e.g., MongoDB / document store)
- **Pros:** Flexible document schema for `top_reasons`.
- **Cons:**
  - No native relational foreign keys or cross-table constraints between `scoring_runs`, `customers`, and `churn_predictions`.
  - Adds unnecessary operational complexity for a clearly relational 3-table workload.

## Decision

### 1. Database engine, ORM, and migrations
- **Engine:** PostgreSQL 16 (`postgres:16-alpine` via Docker Compose locally, bound to `127.0.0.1:5432`, and as a GitHub Actions service container in CI).
- **Shared package (`packages/db/`):** Installable `churn-db` package using SQLAlchemy 2.0, Alembic migrations, and `psycopg[binary]` (psycopg v3) with `postgresql+psycopg://` connection URLs read from `DATABASE_URL`.

### 2. Three-table schema (`churn_db.models`)
- **`customers`:** Stores synthetic subscriber contact details once (`msno VARCHAR(64)` PK, `full_name`, `email`, `phone`, `created_at TIMESTAMPTZ`). Because KKBox provides no PII, `T-3` (or a seed step) generates deterministic synthetic contacts per `msno` so the retention dashboard and CSV export remain realistic without exposing real user data.
- **`scoring_runs`:** Append-only audit log of weekly batch runs (`id` PK, `run_date`, `status`, `model_version`, `threshold`, `total_scored`, `error_message`, `started_at TIMESTAMPTZ`, `finished_at TIMESTAMPTZ`).
  - `CHECK` constraint restricts `status` to `'running' | 'success' | 'failed'`.
  - Partial unique index `uq_scoring_runs_running_date` on `(run_date) WHERE status = 'running'` prevents overlapping concurrent runs on the same date while allowing re-runs after `success` or `failed`.
  - Composite index `ix_scoring_runs_status_date_id` on `(status, run_date DESC, id DESC)` lets the API fetch the latest `success` run (and detect newer `failed` runs) quickly.
- **`churn_predictions`:** Stores one prediction row per `(run_id, msno)` (`id` PK, `run_id` FK, `msno` FK, `churn_probability`, `is_high_risk`, `risk_tier`, `top_reasons JSONB`).
  - No redundant `scored_at` column: `scoring_runs.finished_at` is already available via `run_id`.
  - `UNIQUE (run_id, msno)` guarantees idempotent per-run writes.
  - `CHECK` constraints enforce `0.0 <= churn_probability <= 1.0` and `risk_tier IN ('high', 'medium', 'low')`.
  - Partial composite index `ix_churn_predictions_run_prob_high_risk` on `(run_id, churn_probability DESC) WHERE is_high_risk = TRUE` optimizes the dashboard's top-500 high-risk query.

### 3. `top_reasons` JSONB contract (`NaN` → `null`)
- Shape: 3-item JSON array `[{"feature": "<name>", "value": <number | null>, "impact": <float>}]`, sorted by `abs(impact)` descending.
- **Important for T-3:** Features like `days_to_expire` can be `NaN` when `no_transactions = 1`. PostgreSQL `JSONB` enforces strict JSON and rejects `NaN`, so the `T-3` batch scoring job must convert `NaN` to `None` (`null`) before writing to `top_reasons`.

## Consequences
- Schema changes are versioned in `packages/db/alembic/versions/` and tested against real PostgreSQL 16 in CI.
- Both `ml` (`T-3`) and `services/api` (`T-4`) share `churn-db` models and `session.py` without duplicating table definitions.
- Synthetic contacts live in `customers` and never contain real user PII.
