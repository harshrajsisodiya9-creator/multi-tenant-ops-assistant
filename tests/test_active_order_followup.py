"""Follow-ups like "cancel it" resolve to the order discussed in earlier turns."""
from __future__ import annotations

import pytest

from app.graph.conversation_store import ConversationStore
from app.graph.nodes import policy_fan_out as fan_out
from app.graph.nodes import response_agent
from app.graph.schemas import PolicyDecision

T, C, CONV = "megamart", "CUST-MM-001", "conv-1"


def _result(intent: str, status: str, order_id: str | None = None) -> dict:
    return {
        "intent": intent,
        "status": status,
        "entities": {"order_id": order_id} if order_id else {},
    }


# ── Response agent: which order becomes "it" ─────────────────────────


class TestUpdateActiveOrder:
    @pytest.fixture(autouse=True)
    def _store(self, monkeypatch):
        self.store = ConversationStore()
        monkeypatch.setattr(response_agent, "conversation_store", self.store)

    def _active(self):
        return self.store.get_snapshot(T, C, CONV)["active_order_id"]

    def test_single_fulfilled_order_becomes_active(self):
        response_agent._update_active_order(
            T, C, CONV, [_result("order_status", "fulfilled", "ORD-MM-1001")],
        )
        assert self._active() == "ORD-MM-1001"

    def test_blocked_order_still_becomes_active(self):
        response_agent._update_active_order(
            T, C, CONV, [_result("refund", "blocked", "ORD-MM-1001")],
        )
        assert self._active() == "ORD-MM-1001"

    def test_two_orders_in_one_turn_clear_active(self):
        self.store.set_active_order(T, C, CONV, "ORD-MM-1000")
        response_agent._update_active_order(T, C, CONV, [
            _result("order_status", "fulfilled", "ORD-MM-1001"),
            _result("order_status", "fulfilled", "ORD-MM-1002"),
        ])
        assert self._active() is None

    def test_same_order_twice_is_not_ambiguous(self):
        response_agent._update_active_order(T, C, CONV, [
            _result("order_status", "fulfilled", "ORD-MM-1001"),
            _result("refund", "awaiting_human", "ord-mm-1001"),
        ])
        assert self._active() == "ORD-MM-1001"

    def test_turn_without_orders_keeps_previous(self):
        self.store.set_active_order(T, C, CONV, "ORD-MM-1001")
        response_agent._update_active_order(T, C, CONV, [_result("thanks", "fulfilled")])
        assert self._active() == "ORD-MM-1001"

    def test_failed_order_intent_is_ignored(self):
        self.store.set_active_order(T, C, CONV, "ORD-MM-1001")
        response_agent._update_active_order(
            T, C, CONV, [_result("cancel_order", "failed", "ORD-MM-1002")],
        )
        assert self._active() == "ORD-MM-1001"


# ── Policy fan-out: "it" resolves to the active order ────────────────


class TestResolveFromActiveOrder:
    @pytest.fixture(autouse=True)
    def _orders(self, monkeypatch):
        orders = {
            "ORD-MM-1001": {"order_id": "ORD-MM-1001", "product": "Wireless Headphones"},
            "ORD-MM-1002": {"order_id": "ORD-MM-1002", "product": "Desk Lamp"},
        }
        monkeypatch.setattr(
            fan_out, "get_order_scoped", lambda _t, _c, oid: orders.get(oid),
        )
        monkeypatch.setattr(
            fan_out, "get_customer_orders", lambda _t, _c: list(orders.values()),
        )

    def test_cancel_it_uses_active_order(self):
        entities, decision = fan_out._resolve_order_entity(
            T, C, "cancel_order", {}, "cancel it", "ORD-MM-1001",
        )
        assert decision is None
        assert entities["order_id"] == "ORD-MM-1001"

    def test_no_active_order_asks_which_one(self):
        entities, decision = fan_out._resolve_order_entity(
            T, C, "cancel_order", {}, "cancel it", None,
        )
        assert "order_id" not in entities
        assert decision.reason_code == "MISSING_ORDER_ID"

    def test_active_order_not_owned_is_not_used(self):
        entities, decision = fan_out._resolve_order_entity(
            T, C, "cancel_order", {}, "cancel it", "ORD-OTHER-9999",
        )
        assert "order_id" not in entities
        assert decision.reason_code == "MISSING_ORDER_ID"

    def test_explicit_order_id_wins(self):
        entities, decision = fan_out._resolve_order_entity(
            T, C, "cancel_order", {"order_id": "ORD-MM-1002"}, "cancel it", "ORD-MM-1001",
        )
        assert entities["order_id"] == "ORD-MM-1002"

    def test_node_uses_state_active_order_even_if_reply_paraphrased(self, monkeypatch):
        monkeypatch.setattr(fan_out, "get_tenant_info", lambda _t: {"active": True})
        monkeypatch.setattr(fan_out, "_build_gate_context", lambda **kwargs: kwargs)
        monkeypatch.setattr(
            fan_out, "evaluate_policy",
            lambda _ctx: PolicyDecision(action="allow", reason_code="TEST_ALLOW"),
        )
        state = {
            "tenant_id": T,
            "customer_id": C,
            "user_message": "cancel it",
            "active_order_id": "ORD-MM-1001",
            # The reply never repeats the order ID.
            "conversation_history": [
                {"role": "human", "content": "where are my headphones?"},
                {"role": "assistant", "content": "Your headphones have shipped!"},
            ],
            "router_output": {
                "intent": "cancel_order",
                "entities": {},
                "confidence": 0.92,
                "escalation_signals": [],
                "sub_intents": [],
            },
        }
        result = fan_out.policy_fan_out_node(state)
        assert result["intent_results"][0]["entities"]["order_id"] == "ORD-MM-1001"
