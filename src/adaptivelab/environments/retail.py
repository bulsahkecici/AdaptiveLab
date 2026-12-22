"""Offer simulator with real customers from the Online Retail II dataset (Chen, 2012).

Order values, purchase histories, and the order in which customers arrive are real. How
customers respond to an offer is not in the data, so conversions still follow the simulator.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from adaptivelab.environments.bandits import EcommerceOfferEnv

ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
_WORKBOOK = "online_retail_II.xlsx"
_COLUMNS = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"]
# The first year only builds up purchase histories. Before it, everyone would look new.
FIRST_ORDER_SERVED = pd.Timestamp("2010-12-01")


@dataclass
class Orders:
    """One entry per order, oldest first. The history covers earlier orders only."""

    value: np.ndarray
    previous_orders: np.ndarray
    previous_spending: np.ndarray
    tenure_days: np.ndarray

    def __len__(self) -> int:
        return len(self.value)


def orders_from_lines(lines: pd.DataFrame, served_from: pd.Timestamp = FIRST_ORDER_SERVED) -> Orders:
    """Turn invoice lines into orders with the customer's history at that moment."""
    invoice, code = lines["Invoice"].astype(str), lines["StockCode"].astype(str)
    sale = invoice.str.fullmatch(r"\d{6}") & (lines["Quantity"] > 0) & (lines["Price"] > 0)  # "C..." is a cancellation
    product = code.str.match(r"\d{5}")  # the other codes are postage, fees, and corrections
    kept = lines[sale & product & lines["Customer ID"].notna()]
    kept = kept.assign(value=kept["Quantity"] * kept["Price"])
    orders = kept.groupby("Invoice").agg(customer=("Customer ID", "first"), time=("InvoiceDate", "min"), value=("value", "sum"))
    orders = orders.sort_values("time", kind="stable")
    by_customer = orders.groupby("customer")
    orders["previous_orders"] = by_customer.cumcount()
    orders["previous_spending"] = by_customer["value"].cumsum() - orders["value"]
    orders["tenure_days"] = (orders["time"] - by_customer["time"].transform("min")).dt.days
    orders = orders[orders["time"] >= served_from]
    return Orders(
        *(orders[name].to_numpy(float) for name in ("value", "previous_orders", "previous_spending", "tenure_days"))
    )


def load_orders(archive: Path, cache_dir: Path) -> Orders:
    """Read the workbook from the archive. A compact copy is cached, because Excel is slow to parse."""
    cache = cache_dir / "online_retail_orders.npz"
    if not cache.exists():
        with zipfile.ZipFile(archive) as bundle, bundle.open(_WORKBOOK) as handle:
            sheets = pd.read_excel(handle, sheet_name=None, usecols=_COLUMNS, dtype={"Invoice": str, "StockCode": str})
        first, second = sheets.values()
        # Both sheets contain 1 to 9 December 2010.
        first = first[~first["Invoice"].isin(second["Invoice"])]
        orders = orders_from_lines(pd.concat([first, second], ignore_index=True))
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **vars(orders))
    with np.load(cache) as data:
        return Orders(**{key: data[key] for key in data.files})


class RetailOfferEnv(EcommerceOfferEnv):
    """Serves real orders in their real sequence, from a random starting point.

    Many buyers are wholesalers, and the median order is almost four times the one the simulator
    was written for. Amounts are therefore divided by one constant, so that the medians agree and
    the spread between customers stays real. Device, session activity, and earlier campaign
    response are not in the data and are still generated.
    """

    # Median of the generated carts: exp(4.4).
    MEDIAN_CART = float(np.exp(4.4))

    def __init__(self, orders: Orders, seed: int = 0, horizon: int = 1000, reward_type: str = "net_profit") -> None:
        if len(orders) < horizon:
            raise ValueError(f"{len(orders)} orders cannot fill {horizon} rounds")
        self.orders = orders
        self.scale = self.MEDIAN_CART / float(np.median(orders.value))
        super().__init__(seed=seed, horizon=horizon, reward_type=reward_type)
        self._place_start()

    def _place_start(self) -> None:
        # Its own stream, so the generated features match those of EcommerceOfferEnv.
        self._next = int(np.random.default_rng([self.seed, 3]).integers(len(self.orders) - self.horizon + 1))

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._place_start()

    def context(self) -> np.ndarray | None:
        context = super().context()
        assert context is not None
        i, self._next = self._next % len(self.orders), self._next + 1
        real = {
            "tenure": min(self.orders.tenure_days[i] / 1200.0, 1.0),
            "purchase_frequency": min(self.orders.previous_orders[i] / 20.0, 1.0),
            "historical_spending": np.clip(self.orders.previous_spending[i] * self.scale, 10, 4000) / 4000.0,
            "cart_value": np.clip(self.orders.value[i] * self.scale, 20, self.CART_SCALE) / self.CART_SCALE,
            "returning": float(self.orders.previous_orders[i] > 0),
        }
        for name, value in real.items():
            context[self.FEATURES.index(name)] = value
        return context
