"""Tests for the read-only console endpoints in app/console_api.py."""
from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.auth import TokenClaims, get_authenticated_customer, get_current_tenant
from app.console_api import _policy_summary
from app.database import get_db
from app.main import app

TENANT_ID = uuid4()


def _order(order_id: str, status: str = "delivered") -> SimpleNamespace:
    return SimpleNamespace(
        order_id=order_id,
        product="Lamp",
        category="electronics",
        amount=100,
        total_amount=120,
        status=status,
        order_date=date(2026, 10, 1),
        delivery_date=None,
        tracking_number=None,
        shipping_carrier=None,
        items=[
            SimpleNamespace(
                item_id=f"{order_id}-1", product="Lamp", category="electronics",
                amount=120, status=status,
            )
        ],
    )


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_policy_summary_merges_category_over_default():
    summary = _policy_summary("megamart")
    assert summary["max_auto_refund"] == 10000
    assert summary["max_refunds_per_customer_30d"] == 3
    assert summary["refund_always_escalate"] is False
    assert summary["categories"]["electronics"] == {"returns_allowed": True, "return_window_days": 30}
    # perishables overrides only `allowed`, so the window falls back to the default.
    assert summary["categories"]["perishables"] == {"returns_allowed": False, "return_window_days": 14}


def test_policy_summary_unknown_tenant_is_empty_not_error():
    summary = _policy_summary("no-such-tenant")
    assert summary["max_auto_refund"] is None
    assert summary["categories"] == {}


def test_tenant_requires_api_key(client):
    assert client.get("/tenant").status_code == 422  # missing X-API-Key header


def test_me_requires_customer_token(client):
    app.dependency_overrides[get_current_tenant] = lambda: SimpleNamespace(id=TENANT_ID, name="megamart")
    app.dependency_overrides[get_db] = lambda: MagicMock()
    resp = client.get("/me", headers={"X-API-Key": "k"})
    assert resp.status_code == 401


def test_tenant_overview_shape(client):
    db = MagicMock()
    db.execute.return_value.all.return_value = [("CUST-1", 2)]
    db.scalars.return_value.all.return_value = [
        SimpleNamespace(customer_id="CUST-1", name="Alice", email="a@x.com"),
        SimpleNamespace(customer_id="CUST-2", name="Bob", email="b@x.com"),
    ]
    app.dependency_overrides[get_current_tenant] = lambda: SimpleNamespace(id=TENANT_ID, name="megamart")
    app.dependency_overrides[get_db] = lambda: db

    body = client.get("/tenant", headers={"X-API-Key": "k"}).json()

    assert body["tenant_id"] == str(TENANT_ID)
    assert body["policy"]["support_email"] == "support@megamart.com"
    assert body["customers"] == [
        {"customer_id": "CUST-1", "name": "Alice", "email": "a@x.com", "order_count": 2},
        {"customer_id": "CUST-2", "name": "Bob", "email": "b@x.com", "order_count": 0},
    ]


def test_me_returns_orders_and_counts_recent_refunds(client):
    recent = SimpleNamespace(order_id="O-1", amount=50, refund_date=date.today() - timedelta(days=3))
    old = SimpleNamespace(order_id="O-2", amount=70, refund_date=date.today() - timedelta(days=90))
    db = MagicMock()
    db.scalar.return_value = SimpleNamespace(name="Alice")
    db.scalars.side_effect = [
        MagicMock(all=MagicMock(return_value=[_order("O-1", "refunded"), _order("O-2")])),
        MagicMock(all=MagicMock(return_value=[recent, old])),
    ]
    app.dependency_overrides[get_authenticated_customer] = lambda: TokenClaims(
        tenant_id=str(TENANT_ID), customer_id="CUST-1", email="a@x.com",
    )
    app.dependency_overrides[get_db] = lambda: db

    body = client.get("/me").json()

    assert body["name"] == "Alice"
    assert [o["order_id"] for o in body["orders"]] == ["O-1", "O-2"]
    assert body["orders"][0]["status"] == "refunded"
    assert body["orders"][0]["amount"] == 120  # total_amount wins over line amount
    assert body["orders"][0]["items"][0]["item_id"] == "O-1-1"
    assert body["refunds_last_30d"] == 1
    assert len(body["refunds"]) == 2


def test_dev_tenants_hides_test_leftovers(client):
    db = MagicMock()
    db.execute.return_value.all.return_value = [
        (TENANT_ID, "megamart", 6, 22),
        (uuid4(), "kb-test-abc", 0, 0),
    ]
    app.dependency_overrides[get_db] = lambda: db

    body = client.get("/dev/tenants").json()

    assert [t["name"] for t in body] == ["megamart"]
    assert body[0]["customer_count"] == 6
