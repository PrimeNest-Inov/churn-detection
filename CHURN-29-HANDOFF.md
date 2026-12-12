# CHURN-29 (T-4) — Antigravity Mentoring Handoff

> **How to use at home:** Open this repo in Antigravity, paste/reference this file (`CHURN-29-HANDOFF.md`), and say: *"Is file ko parho aur exact yahin se mujhe guide karna continue karo (NO CODE)."*

---

## 1. Strict Mentoring Rules (Follow Exactly)

- **Language:** Roman Urdu + simple English mix (easy, encouraging tone).
- **NO CODE, EVER:** Do NOT give Python/SQL/YAML code snippets or copy-paste answers.
- **Tiny slices only:** Give **1 small task at a time** with clear goal, plain-English steps, hints, and "Done kab maanoge?" check.
- **Build intuition, not jargon:** The user knows basic Python syntax but is building engineering intuition and is new to FastAPI / `app.state` / SQLAlchemy 2.0. Always explain **why** using simple everyday analogies first (no jargon walls).
- **Verify after each slice:** When the user says "done", read their actual file(s) and give gentle, targeted feedback before moving to the next slice.
- **No auto-edits:** Let the user write the code themselves unless they explicitly ask you to edit a file.

---

## 2. Project & Ticket Context

- **Project:** TuneLoop churn prediction pilot (`PrimeNest-Inov/churn-detection`)
- **Current branch:** `feature/CHURN-29-fastapi-read-layer`
- **Current task:** **T-4 (`CHURN-29`) — FastAPI Read Layer**
- **Previous tasks:**
  - T-1 (`CHURN-26`): `ml/` (`churn_ml` package: `features.py`, `predictor.py`, `export.py`, parity test) — done.
  - T-2: PostgreSQL schema + local Docker Postgres + Alembic (`packages/db/src/churn_db/`) — done.
  - T-3 (`CHURN-28`): Weekly batch scoring job + SHAP + SHA-256 verification — done.
- **Existing DB layer (`packages/db/src/churn_db/`):**
  - `session.py` already has `get_database_url()`, `make_engine(database_url=None)`, and `make_session_factory(engine=None)`.
  - `models.py` has 3 tables:
    - `Customer` (`customers`): `msno` (PK), `full_name`, `email`, `phone`, `created_at`
    - `ScoringRun` (`scoring_runs`): `id` (PK), `run_date`, `status` (`running`/`success`/`failed`), `model_version`, `threshold`, `total_scored`, `error_message`, `started_at`, `finished_at`. Index: `ix_scoring_runs_status_date_id` on `(status, run_date DESC, id DESC)`.
    - `ChurnPrediction` (`churn_predictions`): `id` (PK), `run_id` (FK), `msno` (FK), `churn_probability`, `is_high_risk`, `risk_tier` (`high`/`medium`/`low`), `top_reasons` (JSONB). Unique: `(run_id, msno)`. Partial index: `ix_churn_predictions_run_prob_high_risk` on `(run_id, churn_probability DESC) WHERE is_high_risk = TRUE`.

---

## 3. Tech Lead Approved Requirements (4 Locked Catches)

1. **Exact Route Contract:**
   - `GET /health` (root — runs `SELECT 1`; `200` if DB OK, `503` if DB down)
   - `GET /api/runs/latest` (run metadata + `has_newer_failure`; empty DB returns `200 OK`, not `404`/`500`)
   - `GET /api/predictions` (paginated: `page >= 1`, `1 <= page_size <= 100`, optional `risk_tier` filter; default `high` must filter on `is_high_risk = TRUE` to hit the partial index; empty DB returns `200 OK`)
   - `GET /api/predictions/export` (CSV download via `StreamingResponse`, `media_type="text/csv; charset=utf-8"`, `Content-Disposition: attachment; filename="churn_high_risk.csv"`, empty DB returns `200 OK` with header-only CSV)

2. **CSV Export Edge Cases:**
   - Explicit `LIMIT 500` using named constant `MAX_EXPORT_ROWS = 500`.
   - **CSV formula injection guard:** Synthetic phones start with `+92-300-...`. Any string cell starting with `=`, `+`, `-`, or `@` must get a leading single quote (`'`) prepended (add unit test for this).

3. **Session Lifecycle & Packaging:**
   - Normal endpoints use `get_db` dependency (yield session inside `with session_factory() as session:`).
   - CSV `StreamingResponse` generator opens/closes its own session from `session_factory` so it never closes prematurely.
   - `session_factory` lives lazily on `request.app.state` (so importing `churn_api.main` without `DATABASE_URL` never crashes, and tests can inject a test DB factory).
   - Do **not** add relative path for `churn-db` in `services/api/pyproject.toml` (breaks Docker builds). CI installs `-e ./ml -e ./packages/db -e ./services/api -r requirements-dev.txt`. `httpx==0.29.0` pinned in `requirements-dev.txt` for FastAPI `TestClient`.

4. **ADR 0001 Boundary Guard:**
   - Add a test in `tests/test_api.py` verifying that importing `churn_api.main` does **not** load `lightgbm`, `sklearn`, `pandas`, or `numpy` into `sys.modules`.

**TL Execution Order / Commit Plan:**
1. `chore(api): scaffold services/api package, pyproject.toml, and CI wiring`
2. `feat(api): add DB dependency, Pydantic schemas, and indexed read queries`
3. `feat(api): implement /health, /api/runs/latest, /api/predictions, and CSV export endpoints`
4. `test(api): add PostgreSQL 16 API tests and update PROJECT_STATE.md` (`T-3` Done, `T-4` In progress)

---

## 4. 10-Slice Mini-Roadmap & Current Progress

- **Slice 1 — Branch + empty `services/api/src/churn_api/__init__.py`:** Done
- **Slice 2 — `services/api/pyproject.toml` + `requirements-dev.txt` + `.github/workflows/ci.yml`:** Done *(1 tiny cleanup note below)*
- **Slice 3 — `services/api/src/churn_api/deps.py` (`get_session_factory` + `get_db`):** **In Progress (paused here)**
- **Slice 4 — `services/api/src/churn_api/schemas.py`:** Pending
- **Slice 5 — `queries.py` part A (latest success run + `has_newer_failure`):** Pending
- **Slice 6 — `queries.py` part B (paginated predictions + partial index match + total count):** Pending
- **Slice 7 — `queries.py` part C (CSV export query + `LIMIT 500` + formula injection guard):** Pending
- **Slice 8 — `main.py` (4 thin endpoints):** Pending
- **Slice 9 — `tests/test_api.py` (zero ML libs, empty DB, `has_newer_failure`, pagination, CSV guard, `/health`):** Pending
- **Slice 10 — Update `docs/PROJECT_STATE.md`, run `ruff` + `pytest`, commit, push, PR (note T-3 actual hours):** Pending

---

## 5. Exact Where We Left Off

**Uncommitted files right now (`feature/CHURN-29-fastapi-read-layer`):**
- Modified: `.github/workflows/ci.yml` (adds `services/api/pyproject.toml` cache path and `-e ./services/api`)
- Modified: `requirements-dev.txt` (adds `httpx==0.29.0`)
- Untracked: `services/api/pyproject.toml`, `services/api/src/churn_api/__init__.py`, `services/api/src/churn_api/deps.py`

**Minor pending cleanup from Slice 2:**
- `services/api/pyproject.toml` currently still lists `"churn-db"` in `dependencies`. Advise removing it so isolated installs/Docker layers never search PyPI for `churn-db`.

**Current state of `services/api/src/churn_api/deps.py` (what user already typed):**
- User imported `Request` from `fastapi` and `make_session_factory` from `churn_db.session`.
- User started `def get_session_factory(request: Request):`.
- **Remaining tiny fixes inside `get_session_factory` for user to do:**
  1. Remove the line overwriting `request = Request` (FastAPI passes the real request object).
  2. In the `if not answer:` block, save the result of `make_session_factory()` onto both `request.app.state.session_factory` and the local variable (`answer`), not a separate unused variable.
  3. Return that factory at the end.
- **After that (part 2 of Slice 3):** guide the user to write `get_db` (generator dependency using `Depends(get_session_factory)` and `with session_factory() as session: yield session`).

**Analogy that clicked for the user:**
- `session` = one phone call to Postgres (open → query → close).
- `session_factory` = the phone machine that creates a new call for each request.
- `request.app.state` = a storage box on the FastAPI app (empty on first prod request so we fill it lazily; pre-filled in tests with the test DB machine).

**Teaching note:**
The user understands concepts well once analogies are used, and is specifically practicing translating a plain-English blueprint into actual FastAPI/Python lines. Keep giving plain-word line-by-line blueprints **without writing the code for them**.
