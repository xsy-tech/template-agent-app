"""A Monte Carlo price simulation for one product, in plain NumPy.

The agent calls ``simulate`` for each price it compares, and the canvas shows
this function's source, so what people read is what ran.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from utils.data import JACKET, JACKET_SUPPLY, Product

RUNS = 2_000
WEEKS = len(JACKET_SUPPLY)


@dataclass(frozen=True)
class Outcome:
    price: float
    label: str
    units: np.ndarray  # Units sold per run and week, shape (RUNS, WEEKS)
    demand: np.ndarray  # Units people wanted, same shape
    margin: np.ndarray  # Gross margin per run, over all weeks

    def p(self, q: float, values: np.ndarray | None = None) -> float:
        return float(np.percentile(self.margin if values is None else values, q))

    @property
    def units_sold(self) -> float:
        return float(np.median(self.units.sum(axis=1)))

    @property
    def lost_units(self) -> float:
        return float(np.median((self.demand - self.units).sum(axis=1)))


def simulate(
    product: Product, price: float, supply: list[int], seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """按给定价格模拟每次运行中各周的销量和需求量。

    需求遵循恒定价格弹性曲线，弹性和每周波动通过随机抽样估计。
    每周销量以当周供货量为上限。
    """
    rng = np.random.default_rng(seed)  # 所有价格使用同一组模拟情景
    elasticity = rng.normal(product.elasticity, product.elasticity_sd, size=(RUNS, 1))
    noise = rng.lognormal(mean=0, sigma=0.16, size=(RUNS, len(supply)))
    demand = product.weekly_demand * (price / product.price) ** elasticity * noise
    sold = np.minimum(demand, np.array(supply))
    return sold, demand


def compare(changes: tuple[float, ...] = (-0.10, 0.0, 0.10)) -> list[Outcome]:
    """Simulate the product at its current price and at each relative change."""
    outcomes = []
    for change in changes:
        price = round(JACKET.price * (1 + change))
        units, demand = simulate(JACKET, price, JACKET_SUPPLY)
        margin = (units * (price - JACKET.unit_cost)).sum(axis=1)
        label = "Current price" if change == 0 else f"{change:+.0%}"
        outcomes.append(Outcome(price, label, units, demand, margin))
    return outcomes
