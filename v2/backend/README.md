# ServicePulse AI V2 — Backend API

FastAPI serving layer for ServicePulse AI V2 (`v2/backend/`).

## Architecture
- `config.py`: Environment-backed paths (`SP_V2_*`) and policy defaults.
- `database.py`: Read-only SQLAlchemy session management (`PRAGMA query_only = ON`) over `servicepulse_v2_clean.db`.
- `services/model_service.py`: Lifespan/singleton loader for `churn_bundle_seed42.joblib` and `t_learner_seed42.joblib`, 59-feature schema validation, customer-level risk factor extraction, uplift segmentation, and Override-3 Net Value policy evaluation.
- `services/customer_service.py`: Startup batch scoring and SQLite drilldown (`repair_orders`, `service_lines`, `service_category_state_view`).
- `services/analytics_service.py`: Executive overview, churn intelligence, wallet-gap summary, uplift segments, recommendation queue, what-if simulator, and Phase 6/7/8/8.2/8.3 artifact readers.

## Endpoints (`/api/v2`)
- `GET /api/v2/health`
- `GET /api/v2/customers` (search, risk, dealership, segment, category filters, sorting, pagination)
- `GET /api/v2/customers/{customer_id}`
- `POST /api/v2/predict`
- `GET /api/v2/overview`
- `GET /api/v2/churn-intelligence`
- `GET /api/v2/wallet-gap`
- `GET /api/v2/segments`
- `GET /api/v2/recommendations`
- `POST /api/v2/simulator/what-if`
- `GET /api/v2/experiments`
- `GET /api/v2/model-performance`
