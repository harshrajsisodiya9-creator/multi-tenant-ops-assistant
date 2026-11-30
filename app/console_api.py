"""Read-only endpoints that let the web console show live database state.

Every response is built from Postgres at request time, so changes made by the
agent (refunds, cancellations) or by hand show up on the next fetch.
"""
from __future__ import annotations

from datetime import date, timedelta
from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.auth import TokenClaims, get_authenticated_customer, get_current_tenant
from app.config import setting
from app.database import get_db
from app.graph.policy_loader import get_tenant_config
from app.models import Customer, Order, RefundHistory, Tenant

router = APIRouter()

_REFUND_WINDOW_DAYS = 30


def _policy_summary(tenant_name: str) -> dict:
    # Policy YAML files are keyed by tenant name (e.g. policies/megamart.yaml).
    cfg = get_tenant_config(tenant_name)
    default_return = (cfg.get("default") or {}).get("return_policy") or {}
    categories = {}
    for name, cat in (cfg.get("categories") or {}).items():
        ret = {**default_return, **((cat or {}).get("return_policy") or {})}
        categories[name] = {
            "returns_allowed": ret.get("allowed", True),
            "return_window_days": ret.get("window_days"),
        }
    return {
        "support_email": cfg.get("support_email"),
        "max_auto_refund": cfg.get("max_auto_refund"),
        "max_refunds_per_customer_30d": cfg.get("max_refunds_per_customer_30d"),
        "refund_always_escalate": bool(cfg.get("refund_always_escalate", False)),
        "default_return_window_days": default_return.get("window_days"),
        "categories": categories,
    }


def _serialize_order(o: Order) -> dict:
    return {
        "order_id": o.order_id,
        "product": o.product,
        "category": o.category,
        "amount": o.total_amount or o.amount,
        "status": o.status,
        "order_date": o.order_date.isoformat() if o.order_date else None,
        "delivery_date": o.delivery_date.isoformat() if o.delivery_date else None,
        "tracking_number": o.tracking_number,
        "shipping_carrier": o.shipping_carrier,
        "items": [
            {
                "item_id": i.item_id,
                "product": i.product,
                "category": i.category,
                "amount": i.amount,
                "status": i.status,
            }
            for i in o.items
        ],
    }


@router.get("/tenant")
def tenant_overview(
    tenant: Tenant = Depends(get_current_tenant),
    db: Session = Depends(get_db),
):
    """Tenant profile, policy summary and customer list with live order counts."""
    order_counts = dict(
        db.execute(
            select(Order.customer_id, func.count(Order.id))
            .where(Order.tenant_id == tenant.id)
            .group_by(Order.customer_id)
        ).all()
    )
    customers = db.scalars(
        select(Customer)
        .where(Customer.tenant_id == tenant.id)
        .order_by(Customer.customer_id)
    ).all()
    return {
        "tenant_id": str(tenant.id),
        "name": tenant.name,
        "policy": _policy_summary(tenant.name),
        "customers": [
            {
                "customer_id": c.customer_id,
                "name": c.name,
                "email": c.email,
                "order_count": order_counts.get(c.customer_id, 0),
            }
            for c in customers
        ],
    }


@router.get("/me")
def customer_snapshot(
    claims: TokenClaims = Depends(get_authenticated_customer),
    db: Session = Depends(get_db),
):
    """The signed-in customer's orders and refund history, scoped by their JWT."""
    tenant_id = UUID(claims.tenant_id)
    customer = db.scalar(
        select(Customer).where(
            Customer.tenant_id == tenant_id,
            Customer.customer_id == claims.customer_id,
        )
    )
    orders = db.scalars(
        select(Order)
        .options(selectinload(Order.items))
        .where(Order.tenant_id == tenant_id, Order.customer_id == claims.customer_id)
        .order_by(Order.order_date.desc().nulls_last(), Order.order_id)
    ).all()
    refunds = db.scalars(
        select(RefundHistory)
        .where(
            RefundHistory.tenant_id == tenant_id,
            RefundHistory.customer_id == claims.customer_id,
        )
        .order_by(RefundHistory.refund_date.desc())
    ).all()
    cutoff = date.today() - timedelta(days=_REFUND_WINDOW_DAYS)
    return {
        "customer_id": claims.customer_id,
        "name": customer.name if customer else "",
        "email": claims.email,
        "orders": [_serialize_order(o) for o in orders],
        "refunds": [
            {
                "order_id": r.order_id,
                "amount": r.amount,
                "refund_date": r.refund_date.isoformat(),
            }
            for r in refunds
        ],
        "refunds_last_30d": sum(1 for r in refunds if r.refund_date >= cutoff),
    }


if setting.console_routes_enabled:

    @router.get("/dev/tenants")
    def dev_list_tenants(db: Session = Depends(get_db)):
        """Tenant directory for the console's home page. Dev/test only, like /dev/token."""
        rows = db.execute(
            select(
                Tenant.id,
                Tenant.name,
                select(func.count(Customer.id))
                .where(Customer.tenant_id == Tenant.id)
                .scalar_subquery(),
                select(func.count(Order.id))
                .where(Order.tenant_id == Tenant.id)
                .scalar_subquery(),
            ).order_by(Tenant.name)
        ).all()
        result = []
        for tid, name, customers, orders in rows:
            cfg = get_tenant_config(name)
            # Skip leftovers from test runs: no customers and no policy file.
            if not customers and not cfg:
                continue
            result.append(
                {
                    "tenant_id": str(tid),
                    "name": name,
                    "support_email": cfg.get("support_email"),
                    "customer_count": customers,
                    "order_count": orders,
                }
            )
        return result
