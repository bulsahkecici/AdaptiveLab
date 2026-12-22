from adaptivelab.fairness.audit import segment_audit


def test_segment_audit_handles_a_pending_reward():
    audit = segment_audit(
        [
            {"customer_segment": "new", "selected_action": "no_discount", "reward": 1.0},
            {"customer_segment": "loyal", "selected_action": "free_shipping", "reward": None},
        ]
    )
    assert "allocation_disparity" in audit
