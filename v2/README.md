# ServicePulse AI V2 — After-Sales Churn & Uplift Intelligence Platform

Isolated V2 application integrating the 6-family point-in-time feature store, calibrated 5-model churn pipeline, 5-arm T-learner uplift policy engine, and enterprise React SaaS frontend. V1 under `backend/`, `frontend/`, `data/`, and `artifacts/` remains untouched.

## Exact Windows PowerShell Run Commands

### 1. Create & Activate Python 3.11 Virtual Environment (from extracted repo root)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Backend Dependencies
```powershell
pip install -r v2\requirements_v2.txt
```

### 3. Start V2 FastAPI Backend (port 8001)
```powershell
.\.venv\Scripts\python.exe -m uvicorn v2.backend.main:app --host 127.0.0.1 --port 8001
```
OpenAPI docs: `http://127.0.0.1:8001/docs`

### 4. Install Frontend Dependencies, Build & Start React App (port 5174, second terminal)
```powershell
cd v2\frontend
npm ci
npm run typecheck
npm run build
npm run preview -- --port 5174
```
(Or run `npm run dev` for hot-reloading development mode.)

---

## Testing Commands (Submission Runtime vs. Full Development Repository)

### 1. Submission / Runtime Test Suite (run from extracted `< 20 MB` ZIP)
Verifies database schema and serving data, model loading and live predictions, customer search/filters/profile, wallet-gap category intervals and exclusivity, V1 tiered risk replay, corrected V1/V2 comparison claims, heuristic risk-indicator labeling, majority-class & warranty-only baselines, segment threshold sensitivity, what-if net-value calculation, and all 9 frontend modules:
```powershell
.\.venv\Scripts\python.exe -m pytest v2\tests\test_v2_submission.py v2\tests\test_v2_phase9a.py v2\tests\test_v2_phase9b.py -v
```

### 2. Full Development / Research Test Suite (63 tests — full development workspace)
Requires the uncompacted research databases (`v2/db/servicepulse_v2.db`, `v2/db/raw/servicepulse_v2_raw.db`, `v2/db/ground_truth_v2.csv.gz`), full `135,149`-row `features_v2.csv.gz`, and intermediate `.npz`/`.png` evaluation artifacts excluded from the `< 20 MB` submission ZIP (all regenerable from the included `v2/data_gen`, `v2/data_quality`, `v2/features`, `v2/models`, and `v2/evaluation` scripts):
```powershell
.\.venv\Scripts\python.exe -m pytest v2\tests -v
```

---

## Implementation Scope & Deck Alignment Notes

- **Database Packaging Scope:** `14-table schema; 8 tables populated in this submission package.` (The full development workspace retains all 14 tables; the `< 20 MB` submission package retains the 8 serving tables: `customers`, `vehicles`, `dealerships`, `service_advisors`, `repair_orders`, `service_lines`, `payments_invoices`, `contact_preference_events`.)
- **Change from Submitted Deck (`Net Value <= 0` Policy Rule):** When simulated incremental net value is `<= 0` (and the customer is neither opted out nor a predicted Sleeping Dog), V2 keeps the standard service reminder (`reminder`) with no extra outreach. Predicted **Sleeping Dogs** and **opted-out** customers have **all** contact suppressed (`none`), including reminders, in both recommendations and policy replay.
- **Planned / Not Built Features:** Contextual Bandit exploration/online policy updates and automated monthly model retraining pipelines are **planned** roadmap items for future production deployment and are **not** built in this V2 release.

---

## Documentation Index
- [DEMO_SCRIPT.md](DEMO_SCRIPT.md) — 3-minute hackathon walkthrough
- [DEMO_SCRIPT_60S.md](DEMO_SCRIPT_60S.md) — 60-second recording script
- [PILOT_VALIDATION_PLAN.md](PILOT_VALIDATION_PLAN.md) — Proposed 10%-holdout real dealership pilot
- [docs/MODEL_IMPROVEMENT_REPORT.md](docs/MODEL_IMPROVEMENT_REPORT.md) — Simulator audit, Precision@k/Lift@k, business-cost threshold sensitivity
- [docs/UPLIFT_MODEL_COMPARISON.md](docs/UPLIFT_MODEL_COMPARISON.md) — T-Learner vs. X-Learner 5-seed comparison & segment uncertainty
- [docs/FEATURE_AUDIT.md](docs/FEATURE_AUDIT.md) — 59-feature coverage & leakage audit
- [docs/SIMULATION_AND_REALITY_LIMITATIONS.md](docs/SIMULATION_AND_REALITY_LIMITATIONS.md) — Simulated vs. real boundary & 10 operational/ML risks
- [docs/FINAL_QA_REPORT.md](docs/FINAL_QA_REPORT.md) & [docs/FINAL_CHANGELOG.md](docs/FINAL_CHANGELOG.md) — QA & changelog; detailed Phase 2–11 audit reports live under `v2/docs/`
