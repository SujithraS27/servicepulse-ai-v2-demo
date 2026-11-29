"""Tests for the additive Win-Back CSV worklist export."""

from __future__ import annotations

import csv
import io

from v2.backend.services.worklist_service import get_recommendations_worklist_csv
from v2.config import ACTIONS


def test_worklist_csv_columns_and_guardrails():
    csv_text = get_recommendations_worklist_csv()
    reader = csv.DictReader(io.StringIO(csv_text))
    assert reader.fieldnames == [
        "customer_id",
        "action",
        "segment",
        "consent_channels",
        "simulated_net_value",
        "never_offered_manager_review",
    ]
    rows = list(reader)
    # 22,165 non-'none' recommendations minus 43 rows lacking active channel consent = 22,122
    assert len(rows) == 22122
    advisor_count = 0
    saw_manager_tag = False
    for r in rows:
        assert r["action"] in ACTIONS and r["action"] != "none"
        assert r["segment"] != "Sleeping Dogs"
        assert r["consent_channels"] != "" and r["consent_channels"] != "None"
        if r["action"] == "advisor_call":
            advisor_count += 1
            assert "Call" in r["consent_channels"]
        if r["never_offered_manager_review"]:
            saw_manager_tag = True
            assert r["never_offered_manager_review"].startswith("Never offered → Manager")
            assert "no task created" in r["never_offered_manager_review"]
    assert advisor_count == 114
    assert saw_manager_tag is True


def test_worklist_csv_action_filter():
    csv_text = get_recommendations_worklist_csv(action="advisor_call")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 114
    assert all(r["action"] == "advisor_call" for r in rows)
