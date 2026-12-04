# Project State

- **Updated:** 2026-12-02
- **Project:** TuneLoop churn prediction pilot
- **Repo:** PrimeNest-Inov/churn-detection · **Jira:** Churn Detection (key `CHURN`)
- **Current task:** T-1 (CHURN-26)

Paste this file at the start of a review or planning session. Update it when a task is merged or a decision changes.

## Goal
A weekly list of up to 500 high-risk monthly subscribers, shown in a simple web dashboard with each user's top churn reasons, contact details and a CSV export.

## Done
- ML notebook: feature engineering + LightGBM pipeline (held-out PR-AUC 0.9107, threshold 0.614), saved as `churn_model.joblib` (`ChurnPredictor` class)
- 6 unit tests for `ChurnPredictor`; CI on every PR (`ruff check`, `ruff format --check`, `pytest`, Python 3.14)
- `main` protected: PR required, squash merge only, required checks "Python (lint + tests)" and "Tech Lead approval" (`tl-approved` label)
- PR #1 (CI setup), PR #2 (PR template), PR #3 (ADR 0001, CHURN-21): merged
- ADR 0001 accepted: monorepo, FastAPI, Next.js with rewrites, weekly batch scoring, `churn_ml` package

## Roadmap (from the Tech Lead, one task at a time)
| Task | What | Jira | Status |
|---|---|---|---|
| T-1 | ML core: `features.py`, export script (`churn_model.joblib` + `metadata.json`), parity test, ADR 0001 update | CHURN-26 | In progress |
| T-2 | PostgreSQL schema (tables, keys, indexes) + local Postgres; ADR 0002 | — | Not started |
| T-3 | Weekly batch scoring job + SHAP top-3 reasons + idempotent upsert | — | Not started |
| T-4 | FastAPI read layer (endpoints, Pydantic schemas, pagination, tests) | — | Not started |
| T-5 | Docker images (API without ML libraries, per ADR 0001) + Docker Compose | — | Not started |
| T-6 | Next.js retention dashboard | — | Not started |

A Jira ticket is created only when the Tech Lead starts that task.

## Decisions
- Monorepo: `apps/web` (Next.js), `services/api` (FastAPI), `ml/` (package `churn_ml`: features, training, export, batch scoring), `docs/adr/` (ADR 0001)
- Scoring is an **offline weekly batch job**; scores are written to the database; the API only reads them and has no ML libraries
- Feature engineering lives in one shared module, `churn_ml/features.py`, used by training and scoring; a parity test guards it against the notebook
- The model is exported with `metadata.json` (threshold 0.614, feature order, library versions); model files are not committed to Git
- SHAP top-3 reasons per user are computed in the batch job, not in the API
- Pilot covers **monthly** subscribers only
- Contact details (name, phone, email) are generated synthetically (KKBox has none)
- All data stays internal: Docker Compose locally, only the Next.js port is published, no public cloud hosting (no Vercel), no third-party AI services
- Database: PostgreSQL (decided in T-2, recorded in ADR 0002)

## Known risks (T-1)
- Moving `ChurnPredictor` to `churn_ml.predictor` breaks the class path stored in the old joblib file; the model must be re-saved
- Once the model file leaves Git, tests that load it will fail in CI; unit tests must use in-memory fixtures
- `.github/workflows/ci.yml` paths for ruff and pytest must follow the new `ml/` layout
- `requirements.txt` does not pin LightGBM yet; pin it to the training version

## Working agreement
- Every task: Jira ticket → branch from `main` (`feature/CHURN-<n>-short-name`) → commits → PR → CI green → Tech Lead review → `tl-approved` → squash merge → ticket Done
- Jira board: To Do → In Progress → Code Review → Done. No sprints, no story points
- **Tech Lead Gem** gives each task, answers questions while coding, and reviews every PR (paste the PR's `.diff`)
- To share code with the Tech Lead, upload `repo_context.txt` (made by `dump_repo.py`) instead of the GitHub import
- Most of each day goes to code; process stays under 30 minutes a day
