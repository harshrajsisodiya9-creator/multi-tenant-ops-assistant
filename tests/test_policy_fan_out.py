from __future__ import annotations

import dataclasses
from datetime import date

import pytest

import app.graph.nodes.policy_fan_out as policy_fan_out_module
from app.graph.nodes.policy_fan_out import policy_fan_out_node

# ORD-TC-2001 is delivered on a fixed date in mock data; pin "today" inside the
# 14-day tiny-candles return window so refund tests don't expire with the calendar.
PINNED_TODAY = date(2026, 11, 20)


@pytest.fixture
def pinned_today(monkeypatch):
    original = policy_fan_out_module._build_gate_context

    def _build_with_pinned_today(*args, **kwargs):
        return dataclasses.replace(original(*args, **kwargs), today=PINNED_TODAY)

    monkeypatch.setattr(policy_fan_out_module, "_build_gate_context", _build_with_pinned_today)


class TestSingleIntent:
    def test_faq_allowed(self):
        state = {
            "tenant_id": "megamart",
            "user_message": "What is your return policy?",
            "router_output": {
                "intent": "faq",
                "entities": {},
                "confidence": 0.95,
                "escalation_signals": [],
                "sub_intents": [],
            },
        }
        result = policy_fan_out_node(state)
        assert len(result["intent_results"]) == 1
        assert result["intent_results"][0]["policy_action"] == "allow"
        assert result["intent_results"][0]["reason_code"] == "FAQ_ALLOWED"
        assert result["policy_decision"]["action"] == "allow"

    def test_order_status_allowed(self):
        state = {
            "tenant_id": "megamart",
            "user_message": "Where is my order?",
            "customer_id": "CUST-MM-001",
            "router_output": {
                "intent": "order_status",
                "entities": {"order_id": "ORD-MM-1001"},
                "confidence": 0.95,
                "escalation_signals": [],
                "sub_intents": [],
            },
        }
        result = policy_fan_out_node(state)
        assert result["intent_results"][0]["policy_action"] == "allow"

    @pytest.mark.usefixtures("pinned_today")
    def test_refund_needs_approval_tiny_candles(self):
        state = {
            "tenant_id": "tiny-candles",
            "user_message": "I want a refund",
            "customer_id": "CUST-TC-001",
            "router_output": {
                "intent": "refund",
                "entities": {"order_id": "ORD-TC-2001"},
                "confidence": 0.9,
                "escalation_signals": [],
                "sub_intents": [],
            },
        }
        result = policy_fan_out_node(state)
        assert result["intent_results"][0]["policy_action"] == "allow"
        assert result["intent_results"][0]["reason_code"] == "REFUND_NEEDS_APPROVAL"
        assert result["intent_results"][0]["constraints"]["needs_approval"] is True

    def test_out_of_scope_blocked(self):
        state = {
            "tenant_id": "megamart",
            "user_message": "Tell me a joke",
            "router_output": {
                "intent": "out_of_scope",
                "entities": {},
                "confidence": 0.9,
                "escalation_signals": [],
                "sub_intents": [],
            },
        }
        result = policy_fan_out_node(state)
        assert result["intent_results"][0]["policy_action"] == "block"

    def test_inactive_tenant_blocked(self):
        state = {
            "tenant_id": "inactive-co",
            "user_message": "I want a refund",
            "router_output": {
                "intent": "refund",
                "entities": {},
                "confidence": 0.9,
                "escalation_signals": [],
                "sub_intents": [],
            },
        }
        result = policy_fan_out_node(state)
        assert result["intent_results"][0]["policy_action"] == "block"
        assert result["intent_results"][0]["reason_code"] == "TENANT_INACTIVE"


class TestMultiIntent:
    def test_two_intents_both_evaluated(self):
        state = {
            "tenant_id": "megamart",
            "user_message": "Check ORD-MM-1001 and refund ORD-MM-1005",
            "customer_id": "CUST-MM-001",
            "router_output": {
                "intent": "order_status",
                "entities": {"order_id": "ORD-MM-1001"},
                "confidence": 0.9,
                "escalation_signals": [],
                "sub_intents": [
                    {
                        "intent": "refund",
                        "entities": {"order_id": "ORD-MM-1005"},
                        "confidence": 0.85,
                    }
                ],
            },
        }
        result = policy_fan_out_node(state)
        assert len(result["intent_results"]) == 2
        assert result["intent_results"][0]["intent"] == "order_status"
        assert result["intent_results"][0]["policy_action"] == "allow"
        assert result["intent_results"][1]["intent"] == "refund"

    def test_primary_decision_backward_compat(self):
        state = {
            "tenant_id": "megamart",
            "user_message": "Check and refund",
            "customer_id": "CUST-MM-001",
            "router_output": {
                "intent": "order_status",
                "entities": {"order_id": "ORD-MM-1001"},
                "confidence": 0.9,
                "escalation_signals": [],
                "sub_intents": [
                    {
                        "intent": "refund",
                        "entities": {"order_id": "ORD-MM-1005"},
                        "confidence": 0.85,
                    }
                ],
            },
        }
        result = policy_fan_out_node(state)
        assert result["policy_decision"]["action"] == "allow"
        assert result["policy_decision"]["reason_code"] == "ORDER_STATUS_ALLOWED"

    @pytest.mark.usefixtures("pinned_today")
    def test_mixed_allow_and_escalate(self):
        state = {
            "tenant_id": "tiny-candles",
            "user_message": "Check order and refund",
            "customer_id": "CUST-TC-001",
            "router_output": {
                "intent": "order_status",
                "entities": {"order_id": "ORD-TC-2001"},
                "confidence": 0.9,
                "escalation_signals": [],
                "sub_intents": [
                    {
                        "intent": "refund",
                        "entities": {"order_id": "ORD-TC-2001"},
                        "confidence": 0.85,
                    }
                ],
            },
        }
        result = policy_fan_out_node(state)
        assert result["intent_results"][0]["policy_action"] == "allow"
        assert result["intent_results"][1]["policy_action"] == "allow"
        assert result["intent_results"][1]["constraints"]["needs_approval"] is True

    def test_all_statuses_pending_after_fan_out(self):
        state = {
            "tenant_id": "megamart",
            "user_message": "FAQ and order check",
            "router_output": {
                "intent": "faq",
                "entities": {},
                "confidence": 0.9,
                "escalation_signals": [],
                "sub_intents": [
                    {
                        "intent": "order_status",
                        "entities": {"order_id": "ORD-MM-1001"},
                        "confidence": 0.85,
                    }
                ],
            },
            "customer_id": "CUST-MM-001",
        }
        result = policy_fan_out_node(state)
        for ir in result["intent_results"]:
            assert ir["status"] == "pending"
