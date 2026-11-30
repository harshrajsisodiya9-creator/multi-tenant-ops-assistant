"""The console's /dev/* routes under APP_ENV=prod, gated by CONSOLE_DEMO_ENABLED."""
from __future__ import annotations

import importlib
from datetime import datetime, timezone
from uuid import uuid4

import jwt
import pytest
from fastapi import Header, HTTPException
from fastapi.testclient import TestClient

TENANT_A_ID = str(uuid4())
TENANT_B_ID = str(uuid4())
SECRET_A = "a" * 40
API_KEY_A = "prod-demo-key-a"


class _Tenant:
    def __init__(self, tid: str):
        self.id = tid
        self.name = "megamart"


def _fake_tenant(x_api_key: str = Header(...)):
    if x_api_key != API_KEY_A:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return _Tenant(TENANT_A_ID)


def _reload_app():
    import app.config
    import app.console_api
    import app.main

    importlib.reload(app.config)
    importlib.reload(app.console_api)
    importlib.reload(app.main)
    return app.main.app


@pytest.fixture()
def prod_app(monkeypatch):
    def build(demo_enabled: bool):
        monkeypatch.setenv("APP_ENV", "prod")
        monkeypatch.setenv("AGENT_MODE", "prod")
        monkeypatch.setenv("DATABASE_URL", "sqlite://")
        monkeypatch.setenv("CONSOLE_DEMO_ENABLED", "true" if demo_enabled else "false")
        monkeypatch.setenv(f"JWT_SECRET_{TENANT_A_ID.upper().replace('-', '_')}", SECRET_A)

        from app.auth import get_current_tenant

        app = _reload_app()
        app.dependency_overrides[get_current_tenant] = _fake_tenant
        return app

    yield build

    monkeypatch.undo()
    _reload_app()


def _route_paths(app) -> set[str]:
    # Included routers are not flattened into app.routes, so read the schema instead.
    return set(app.openapi()["paths"])


def test_routes_absent_in_prod_without_flag(prod_app):
    app = prod_app(demo_enabled=False)
    paths = _route_paths(app)
    assert "/dev/token" not in paths
    assert "/dev/tenants" not in paths


def test_routes_present_in_prod_with_flag(prod_app):
    app = prod_app(demo_enabled=True)
    paths = _route_paths(app)
    assert "/dev/token" in paths
    assert "/dev/tenants" in paths


def test_mint_requires_api_key(prod_app):
    c = TestClient(prod_app(demo_enabled=True))
    resp = c.post("/dev/token", json={"tenant_id": TENANT_A_ID, "customer_id": "CUST-1"})
    assert resp.status_code == 422


def test_mint_rejects_invalid_api_key(prod_app):
    c = TestClient(prod_app(demo_enabled=True))
    resp = c.post(
        "/dev/token",
        json={"tenant_id": TENANT_A_ID, "customer_id": "CUST-1"},
        headers={"X-API-Key": "wrong"},
    )
    assert resp.status_code == 401


def test_mint_rejects_other_tenant(prod_app):
    c = TestClient(prod_app(demo_enabled=True))
    resp = c.post(
        "/dev/token",
        json={"tenant_id": TENANT_B_ID, "customer_id": "CUST-1"},
        headers={"X-API-Key": API_KEY_A},
    )
    assert resp.status_code == 403


def test_mint_reviewer_token_for_own_tenant_with_capped_expiry(prod_app):
    c = TestClient(prod_app(demo_enabled=True))
    resp = c.post(
        "/dev/token",
        json={
            "tenant_id": TENANT_A_ID,
            "customer_id": "CUST-1",
            "role": "reviewer",
            "expires_minutes": 600,
        },
        headers={"X-API-Key": API_KEY_A},
    )
    assert resp.status_code == 200
    claims = jwt.decode(
        resp.json()["token"], SECRET_A, algorithms=["HS256"],
        audience="support-agent", issuer="storefront",
    )
    assert claims["sub"] == "CUST-1"
    assert claims["tenant_id"] == TENANT_A_ID
    assert claims["role"] == "reviewer"
    lifetime = claims["exp"] - int(datetime.now(timezone.utc).timestamp())
    assert lifetime <= 60 * 60
