"""The metric registry: one definition per business metric, used by dashboards, Q&A and reports.

Every number shown anywhere in InsightFlow comes from these definitions, so "revenue" means the same thing
on the overview page, in a chat answer and in the PDF. Definitions are written in plain English for the owner.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

DIMENSIONS = ["product", "category", "region", "channel", "customer_id"]
DIM_LABELS = {"product": "Product", "category": "Category", "region": "Region", "channel": "Channel", "customer_id": "Customer"}
TIME_GRAINS = ["day", "week", "month", "quarter", "year"]


def _orders(c: set) -> str:
    return "COUNT(DISTINCT CASE WHEN revenue > 0 THEN order_id END)" if "order_id" in c else "COUNT(CASE WHEN revenue > 0 THEN 1 END)"


_PROFIT = "SUM(CASE WHEN cost IS NOT NULL THEN revenue - cost END)"
_COSTED_REV = "SUM(CASE WHEN cost IS NOT NULL THEN revenue END)"


@dataclass(frozen=True)
class MetricDef:
    key: str
    label: str
    kind: str                       # money | int | pct
    build: Callable[[set], "str | None"]
    definition: str
    additive: bool = True
    good_when_up: bool = True
    words: tuple[str, ...] = ()


METRICS: dict[str, MetricDef] = {m.key: m for m in [
    MetricDef("revenue", "Revenue", "money", lambda c: "SUM(revenue)",
              "Net sales: the sum of line amounts after discounts, minus returns and refunds (negative lines).",
              True, True, ("revenue", "sales", "turnover", "income", "sold")),
    MetricDef("orders", "Orders", "int", _orders,
              "Number of distinct orders with positive revenue (counts rows with positive revenue if there is no order ID).",
              False, True, ("orders", "order count", "number of orders", "transactions", "invoices")),
    MetricDef("units", "Units sold", "int", lambda c: "SUM(quantity)" if "quantity" in c else None,
              "Total quantity sold, net of returned quantity.", True, True, ("units", "quantity", "pieces", "items sold", "volume")),
    MetricDef("aov", "Average order value", "money", lambda c: f"SUM(revenue) / NULLIF({_orders(c)}, 0)",
              "Revenue divided by the number of orders.", False, True,
              ("average order value", "aov", "average order", "basket size", "ticket size", "order value")),
    MetricDef("avg_price", "Average selling price", "money",
              lambda c: "SUM(revenue) / NULLIF(SUM(quantity), 0)" if "quantity" in c else None,
              "Revenue per unit sold (after discounts).", False, True, ("average price", "price per unit", "selling price", "avg price")),
    MetricDef("customers", "Active customers", "int",
              lambda c: "COUNT(DISTINCT CASE WHEN revenue > 0 THEN customer_id END)" if "customer_id" in c else None,
              "Distinct customers with at least one purchase in the period.", False, True, ("customers", "buyers", "clients", "active customers")),
    MetricDef("profit", "Gross profit", "money", lambda c: _PROFIT if "cost" in c else None,
              "Revenue minus cost of goods, counted only on lines that have a cost. Check cost coverage before relying on it.",
              True, True, ("profit", "gross profit", "earnings", "profitability", "profitable")),
    MetricDef("margin_pct", "Gross margin %", "pct",
              lambda c: f"100.0 * {_PROFIT} / NULLIF({_COSTED_REV}, 0)" if "cost" in c else None,
              "Gross profit as a percentage of revenue, on lines that have a cost.", False, True,
              ("margin", "profit margin", "gross margin", "margins")),
    MetricDef("discount_rate", "Discount rate %", "pct",
              lambda c: "100.0 * SUM(discount) / NULLIF(SUM(revenue) + SUM(discount), 0)" if "discount" in c else None,
              "Discount given as a percentage of the pre-discount sales value.", False, False, ("discount", "discounts", "discounting")),
    MetricDef("returns", "Returns & refunds", "money", lambda c: "-SUM(CASE WHEN revenue < 0 THEN revenue END)",
              "Total value of negative (refund/return) lines.", True, False, ("returns", "refunds", "returned")),
]}
DIM_WORDS = {
    "product": ("product", "products", "item", "items", "sku", "skus"),
    "category": ("category", "categories"),
    "region": ("region", "regions", "city", "cities", "state", "states", "zone", "zones", "area", "areas", "location"),
    "channel": ("channel", "channels", "platform", "platforms", "marketplace"),
    "customer_id": ("customer", "customers", "client", "clients", "buyer", "buyers"),
}


class MetricUnavailable(ValueError):
    pass
