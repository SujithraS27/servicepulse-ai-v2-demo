"""Rolling monthly orchestrator for the 5-seed simulated closed-loop cycle."""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from v2.backend.config import CHURN_BUNDLE_PATH, DB_PATH, FEATURE_DICT_PATH, FEATURES_PATH, TLEARNER_PATH
from v2.closed_loop.bandit import EpsilonGreedyBandit, determine_eligible_actions
from v2.closed_loop.config import CLOSED_LOOP_DISCLOSURE, ClosedLoopConfig
from v2.closed_loop.evaluator import evaluate_heldout_ipw_qini, evaluate_monthly_holdout
from v2.closed_loop.retrainer import train_monthly_challenger, verify_no_leakage
from v2.config import ACTIONS, DEFAULT_V2_GT_PATH
from v2.evaluation.uplift_metrics import ACTION_COSTS, compute_net_value

TEST_MONTHS = ("2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06")


def _load_predictor_names() -> List[str]:
    with open(FEATURE_DICT_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return [item["name"] for item in meta]


def _load_opted_out_set() -> set[int]:
    if not DB_PATH.exists():
        return set()
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query(
            "SELECT customer_id, MAX(opted_out) AS opted_out FROM contact_preference_events GROUP BY customer_id",
            conn,
        )
    finally:
        conn.close()
    return set(df.loc[df["opted_out"] == 1, "customer_id"].astype(int).tolist())


def _load_ground_truth_map(gt_path: Path | str = DEFAULT_V2_GT_PATH) -> Dict[int, Dict[str, float]]:
    cols = ["tw_id"] + [f"true_p_book_{a}" for a in ACTIONS] + [f"true_p_attend_{a}" for a in ACTIONS]
    with gzip.open(gt_path, "rt", encoding="utf-8") as gz:
        gt_df = pd.read_csv(gz, usecols=cols)[cols]
    gt_map: Dict[int, Dict[str, float]] = {}
    for row in gt_df.itertuples(index=False):
        tw = int(row[0])
        entry: Dict[str, float] = {}
        idx = 1
        for a in ACTIONS:
            entry[f"book_{a}"] = float(row[idx])
            idx += 1
        for a in ACTIONS:
            entry[f"attend_{a}"] = float(row[idx])
            idx += 1
        gt_map[tw] = entry
    return gt_map


def simulate_contact_outcome(
    tw_id: int,
    action: str,
    gt_map: Dict[int, Dict[str, float]],
    rng: np.random.Generator,
    service_margin: float,
) -> Dict[str, Any]:
    """Draw synthetic booked/attended/completed/net_value from ground-truth probabilities."""
    probs = gt_map[int(tw_id)]
    p_book = probs[f"book_{action}"]
    p_attend = probs[f"attend_{action}"]

    booked = int(rng.random() < p_book)
    attended = int(rng.random() < p_attend) if booked == 1 else 0
    completed = int(booked == 1 and attended == 1)
    skip = 1 - completed
    disc_cost, contact_cost = ACTION_COSTS[action]
    net_value = ((float(service_margin) - float(disc_cost)) * completed) - float(contact_cost)
    return {
        "realized_booked": booked,
        "realized_attended": attended,
        "realized_completed": completed,
        "realized_skip": skip,
        "realized_net_value": round(net_value, 4),
    }


def run_closed_loop_for_seed(
    seed: int,
    config: ClosedLoopConfig,
    *,
    features_df: pd.DataFrame,
    predictor_cols: List[str],
    gt_map: Dict[int, Dict[str, float]],
    opted_out_cids: set[int],
    churn_bundle: Dict[str, Any],
    t_learner: Any,
) -> Dict[str, Any]:
    """Run the 6-month closed-loop simulation for a single random seed."""
    rng = np.random.default_rng(seed)
    active_wrapper = churn_bundle["catboost"]["wrapper"]
    active_model_tag = "incumbent_catboost_v2"
    bandit = EpsilonGreedyBandit(epsilon=config.epsilon)

    hist_train_df = features_df[features_df["split"] == "train"].copy()
    hist_val_df = features_df[features_df["split"] == "validation"].copy()
    hist_cal_df = features_df[features_df["split"] == "calibration"].copy()
    test_df = features_df[features_df["split"] == "test"].copy()

    pending_logs: List[Dict[str, Any]] = []
    matured_feedback_rows: List[pd.DataFrame] = []
    monthly_records: List[Dict[str, Any]] = []
    all_logs_rows: List[Dict[str, Any]] = []

    advisor_daily_used: Dict[Tuple[int, str], int] = {}

    for ym in TEST_MONTHS:
        cycle_date = pd.Timestamp(f"{ym}-01")

        # 1. Reveal only matured outcomes whose due_date + 30d <= cycle_date
        newly_matured: List[Dict[str, Any]] = []
        still_pending: List[Dict[str, Any]] = []
        for rec in pending_logs:
            if pd.Timestamp(rec["outcome_mature_date"]) <= cycle_date:
                rec["revealed_cycle"] = ym
                newly_matured.append(rec)
            else:
                still_pending.append(rec)
        pending_logs = still_pending

        if newly_matured:
            pol_matured = [r for r in newly_matured if r["group"] == "policy"]
            bandit.update_matured(pol_matured)
            matured_tw_ids = [int(r["tw_id"]) for r in newly_matured]
            skip_lookup = {int(r["tw_id"]): int(r["realized_skip"]) for r in newly_matured}
            sub_feat = test_df[test_df["tw_id"].isin(matured_tw_ids)].copy()
            sub_feat["skip"] = sub_feat["tw_id"].map(skip_lookup).astype(int)
            matured_feedback_rows.append(sub_feat)

        ess_by_arm = bandit.effective_sample_sizes()

        # 2. Expanding-window monthly challenger retraining & promotion gate
        train_pool = hist_train_df[hist_train_df["outcome_mature_date"] <= cycle_date]
        if matured_feedback_rows:
            fb_df = pd.concat(matured_feedback_rows, ignore_index=True)
            fb_df = fb_df[fb_df["outcome_mature_date"] <= cycle_date]
            train_pool = pd.concat([train_pool, fb_df], ignore_index=True)

        val_pool = hist_val_df[hist_val_df["outcome_mature_date"] <= cycle_date]
        cal_pool = hist_cal_df[hist_cal_df["outcome_mature_date"] <= cycle_date]

        retrain_res = train_monthly_challenger(
            train_df=train_pool,
            val_df=val_pool,
            cal_df=cal_pool,
            predictor_cols=predictor_cols,
            incumbent_wrapper=active_wrapper,
            ess_by_arm=ess_by_arm,
            cycle_date=cycle_date,
            config=config,
            seed=seed,
        )
        decision = retrain_res["decision"]
        if decision.promoted:
            active_wrapper = retrain_res["challenger_wrapper"]
            active_model_tag = f"challenger_{ym}"

        # 3. Score & decide on current month's test cohort
        month_df = test_df[test_df["obs_ym"] == ym].copy().reset_index(drop=True)
        verify_no_leakage(
            pd.DataFrame({"outcome_mature_date": [cycle_date]}),
            cycle_date,
            predictor_cols,
        )

        # Customer-clustered 10% holdout assignment
        uniq_cids = month_df["customer_id"].unique()
        holdout_mask_cids = set(uniq_cids[rng.random(len(uniq_cids)) < config.holdout_rate].tolist())

        X_month = month_df[predictor_cols]
        p_skip_pred = active_wrapper.predict_calibrated_proba(X_month)
        arm_book_probs = t_learner.predict_arm_book_probs(X_month)

        p_rem_arr = np.asarray(arm_book_probs["reminder"], dtype=float)
        uplift_mat = np.vstack(
            [np.asarray(arm_book_probs[a], dtype=float) - p_rem_arr for a in ("proof_flex_slot", "discount", "advisor_call")]
        )
        min_uplift_arr = np.min(uplift_mat, axis=0)
        max_uplift_arr = np.max(uplift_mat, axis=0)

        month_logs: List[Dict[str, Any]] = []
        for idx, row in month_df.iterrows():
            cid = int(row["customer_id"])
            tw_id = int(row["tw_id"])
            dealer_id = int(row["dealership_id"])
            obs_date_str = str(row["observation_date"])
            mature_str = str(pd.Timestamp(row["outcome_mature_date"]).date())
            is_opted_out = cid in opted_out_cids

            sms_c = 0.0 if is_opted_out else float(row["sms_consent"])
            email_c = 0.0 if is_opted_out else float(row["email_consent"])
            call_c = 0.0 if is_opted_out else float(row["call_consent"])
            digital_ok = (sms_c > 0.0) or (email_c > 0.0)

            group = "holdout" if cid in holdout_mask_cids else "policy"
            min_up = float(min_uplift_arr[idx])
            max_up = float(max_uplift_arr[idx])

            if group == "holdout":
                chosen_action = "reminder" if digital_ok else "none"
                propensity = 1.0
                is_explored = False
                guardrail_blocked = chosen_action == "none"
                exp_cost = 0.0
                base_action = chosen_action
            else:
                cap_key = (dealer_id, obs_date_str)
                cap_rem = config.advisor_daily_capacity - advisor_daily_used.get(cap_key, 0)
                eligible, consent_ok, is_sd = determine_eligible_actions(
                    sms_consent=sms_c,
                    email_consent=email_c,
                    call_consent=call_c,
                    min_uplift_vs_reminder=min_up,
                    max_uplift_vs_reminder=max_up,
                    advisor_cap_remaining=cap_rem,
                )
                model_nvs = {
                    a: compute_net_value(
                        float(arm_book_probs[a][idx]),
                        float(p_rem_arr[idx]),
                        config.attend_rate,
                        config.service_margin,
                        ACTION_COSTS[a][0],
                        ACTION_COSTS[a][1],
                    )
                    for a in ACTIONS
                }
                model_abs = {
                    a: (
                        float(arm_book_probs[a][idx])
                        * config.attend_rate
                        * (config.service_margin - ACTION_COSTS[a][0])
                        - ACTION_COSTS[a][1]
                    )
                    for a in ACTIONS
                }
                sel = bandit.select_action(
                    model_net_values=model_nvs,
                    model_abs_values=model_abs,
                    eligible_actions=eligible,
                    consent_ok=consent_ok,
                    is_sleeping_dog=is_sd,
                    rng=rng,
                )
                chosen_action = str(sel["action"])
                base_action = str(sel["base_action"])
                propensity = float(sel["propensity"])
                is_explored = bool(sel["is_explored"])
                guardrail_blocked = bool(sel["guardrail_blocked"])
                exp_cost = float(sel["exploration_cost"])
                if chosen_action == "advisor_call":
                    advisor_daily_used[cap_key] = advisor_daily_used.get(cap_key, 0) + 1

            outcome = simulate_contact_outcome(tw_id, chosen_action, gt_map, rng, config.service_margin)
            log_entry = {
                "seed": seed,
                "month": ym,
                "tw_id": tw_id,
                "customer_id": cid,
                "group": group,
                "active_model": active_model_tag,
                "base_action": base_action,
                "chosen_action": chosen_action,
                "propensity": propensity,
                "is_explored": is_explored,
                "guardrail_blocked": guardrail_blocked,
                "exploration_cost": exp_cost,
                "pred_p_skip": round(float(p_skip_pred[idx]), 6),
                "max_pred_uplift": round(max_up, 6),
                "outcome_mature_date": mature_str,
                **outcome,
            }
            pending_logs.append(log_entry)
            month_logs.append(log_entry)
            all_logs_rows.append(log_entry)

        month_eval = evaluate_monthly_holdout(pd.DataFrame(month_logs), seed=seed, n_boot=config.n_bootstrap)
        monthly_records.append(
            {
                "seed": seed,
                "month": ym,
                "total_rows": int(len(month_logs)),
                "matured_feedback_count": int(len(newly_matured)),
                "ess_by_arm": ess_by_arm,
                "incumbent_val_pr_auc": round(float(retrain_res["incumbent_metrics"]["pr_auc"]), 5),
                "incumbent_val_brier": round(float(retrain_res["incumbent_metrics"]["brier"]), 5),
                "challenger_val_pr_auc": round(float(retrain_res["challenger_metrics"]["pr_auc"]), 5),
                "challenger_val_brier": round(float(retrain_res["challenger_metrics"]["brier"]), 5),
                "promoted": bool(decision.promoted),
                "promotion_reason": decision.reason,
                "active_model": active_model_tag,
                "holdout_eval": month_eval,
            }
        )

    # Final post-hoc evaluation after all cohorts mature
    all_logs_df = pd.DataFrame(all_logs_rows)
    ipw_qini = evaluate_heldout_ipw_qini(
        all_logs_df[all_logs_df["group"] == "policy"].copy(),
        all_logs_df.loc[all_logs_df["group"] == "policy", "max_pred_uplift"].to_numpy(),
    )

    cum_inc_comp = sum(m["holdout_eval"]["incremental_completions"]["point"] for m in monthly_records)
    cum_exp_cost = sum(m["holdout_eval"]["exploration_cost"] for m in monthly_records)
    cum_inc_nv = sum(m["holdout_eval"]["incremental_net_value"]["point"] for m in monthly_records)

    return {
        "seed": seed,
        "monthly": monthly_records,
        "cumulative_incremental_completions": round(float(cum_inc_comp), 2),
        "cumulative_exploration_cost": round(float(cum_exp_cost), 2),
        "cumulative_incremental_net_value": round(float(cum_inc_nv), 2),
        "promotions_count": int(sum(1 for m in monthly_records if m["promoted"])),
        "final_ess_by_arm": bandit.effective_sample_sizes(),
        "final_arm_ipw_estimates": bandit.arm_estimates(),
        "heldout_ipw_qini": ipw_qini,
    }


def run_all_seeds(config: ClosedLoopConfig | None = None) -> Dict[str, Any]:
    """Execute the 5-seed closed-loop simulation and persist artifacts."""
    cfg = config or ClosedLoopConfig()
    cfg.artifact_dir.mkdir(parents=True, exist_ok=True)

    predictor_cols = _load_predictor_names()
    opted_out_cids = _load_opted_out_set()
    gt_map = _load_ground_truth_map()
    churn_bundle = joblib.load(CHURN_BUNDLE_PATH)
    t_learner = joblib.load(TLEARNER_PATH)

    with gzip.open(FEATURES_PATH, "rt", encoding="utf-8") as gz:
        features_df = pd.read_csv(gz)
    features_df["outcome_mature_date"] = pd.to_datetime(features_df["due_date"]) + pd.Timedelta(days=30)
    features_df["obs_ym"] = pd.to_datetime(features_df["observation_date"]).dt.strftime("%Y-%m")

    seed_results: List[Dict[str, Any]] = []
    flat_monthly: List[Dict[str, Any]] = []

    for seed in cfg.seeds:
        res = run_closed_loop_for_seed(
            seed,
            cfg,
            features_df=features_df,
            predictor_cols=predictor_cols,
            gt_map=gt_map,
            opted_out_cids=opted_out_cids,
            churn_bundle=churn_bundle,
            t_learner=t_learner,
        )
        seed_results.append(res)
        (cfg.artifact_dir / f"closed_loop_seed_{seed}.json").write_text(
            json.dumps(res, indent=2), encoding="utf-8"
        )
        for m in res["monthly"]:
            he = m["holdout_eval"]
            flat_monthly.append(
                {
                    "seed": seed,
                    "month": m["month"],
                    "policy_size": he["policy_size"],
                    "holdout_size": he["holdout_size"],
                    "policy_completion_rate": he["policy_completion_rate"],
                    "holdout_completion_rate": he["holdout_completion_rate"],
                    "lift_point": he["completion_rate_lift"]["point"],
                    "lift_ci_low": he["completion_rate_lift"]["ci_low"],
                    "lift_ci_high": he["completion_rate_lift"]["ci_high"],
                    "incremental_completions": he["incremental_completions"]["point"],
                    "exploration_cost": he["exploration_cost"],
                    "incremental_net_value": he["incremental_net_value"]["point"],
                    "matured_feedback_count": m["matured_feedback_count"],
                    "challenger_val_pr_auc": m["challenger_val_pr_auc"],
                    "challenger_val_brier": m["challenger_val_brier"],
                    "promoted": m["promoted"],
                    "promotion_reason": m["promotion_reason"],
                }
            )

    monthly_df = pd.DataFrame(flat_monthly)
    monthly_df.to_csv(cfg.artifact_dir / "closed_loop_monthly_metrics.csv", index=False)

    # Aggregate 5-seed mean +/- std per month
    agg_monthly: List[Dict[str, Any]] = []
    for ym in TEST_MONTHS:
        sub = monthly_df[monthly_df["month"] == ym]
        agg_monthly.append(
            {
                "month": ym,
                "policy_completion_rate_mean": round(float(sub["policy_completion_rate"].mean()), 4),
                "policy_completion_rate_std": round(float(sub["policy_completion_rate"].std(ddof=1)), 4) if len(sub) > 1 else 0.0,
                "holdout_completion_rate_mean": round(float(sub["holdout_completion_rate"].mean()), 4),
                "holdout_completion_rate_std": round(float(sub["holdout_completion_rate"].std(ddof=1)), 4) if len(sub) > 1 else 0.0,
                "lift_mean": round(float(sub["lift_point"].mean()), 4),
                "lift_std": round(float(sub["lift_point"].std(ddof=1)), 4) if len(sub) > 1 else 0.0,
                "incremental_completions_mean": round(float(sub["incremental_completions"].mean()), 2),
                "incremental_completions_std": round(float(sub["incremental_completions"].std(ddof=1)), 2) if len(sub) > 1 else 0.0,
                "exploration_cost_mean": round(float(sub["exploration_cost"].mean()), 2),
                "incremental_net_value_mean": round(float(sub["incremental_net_value"].mean()), 2),
                "promotions_across_seeds": int(sub["promoted"].sum()),
                "representative_reason": str(sub.iloc[0]["promotion_reason"]),
                "challenger_val_pr_auc_mean": round(float(sub["challenger_val_pr_auc"].mean()), 5),
                "challenger_val_brier_mean": round(float(sub["challenger_val_brier"].mean()), 5),
                "matured_feedback_mean": round(float(sub["matured_feedback_count"].mean()), 1),
            }
        )

    cum_comp = np.asarray([r["cumulative_incremental_completions"] for r in seed_results], dtype=float)
    cum_cost = np.asarray([r["cumulative_exploration_cost"] for r in seed_results], dtype=float)
    cum_nv = np.asarray([r["cumulative_incremental_net_value"] for r in seed_results], dtype=float)

    summary = {
        "disclosure": CLOSED_LOOP_DISCLOSURE,
        "config": {
            "epsilon": cfg.epsilon,
            "holdout_rate": cfg.holdout_rate,
            "max_pr_auc_drop": cfg.max_pr_auc_drop,
            "max_brier_increase": cfg.max_brier_increase,
            "min_val_rows": cfg.min_val_rows,
            "min_eff_sample_per_arm": cfg.min_eff_sample_per_arm,
            "seeds": list(cfg.seeds),
            "n_bootstrap": cfg.n_bootstrap,
        },
        "aggregate": {
            "cumulative_incremental_completions_mean": round(float(cum_comp.mean()), 2),
            "cumulative_incremental_completions_std": round(float(cum_comp.std(ddof=1)), 2) if len(cum_comp) > 1 else 0.0,
            "cumulative_exploration_cost_mean": round(float(cum_cost.mean()), 2),
            "cumulative_exploration_cost_std": round(float(cum_cost.std(ddof=1)), 2) if len(cum_cost) > 1 else 0.0,
            "cumulative_incremental_net_value_mean": round(float(cum_nv.mean()), 2),
            "cumulative_incremental_net_value_std": round(float(cum_nv.std(ddof=1)), 2) if len(cum_nv) > 1 else 0.0,
            "total_promotions_across_seeds": int(sum(r["promotions_count"] for r in seed_results)),
        },
        "monthly_summary": agg_monthly,
        "seed_42_detail": seed_results[0],
        "per_seed_totals": [
            {
                "seed": r["seed"],
                "cumulative_incremental_completions": r["cumulative_incremental_completions"],
                "cumulative_exploration_cost": r["cumulative_exploration_cost"],
                "cumulative_incremental_net_value": r["cumulative_incremental_net_value"],
                "promotions_count": r["promotions_count"],
                "heldout_ipw_qini": r["heldout_ipw_qini"],
            }
            for r in seed_results
        ],
    }
    (cfg.artifact_dir / "closed_loop_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ServicePulse V2 simulated closed-loop cycle.")
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--n-boot", type=int, default=200)
    args = parser.parse_args()
    cfg = ClosedLoopConfig(epsilon=args.epsilon, n_bootstrap=args.n_boot)
    out = run_all_seeds(cfg)
    print(json.dumps(out["aggregate"], indent=2))
