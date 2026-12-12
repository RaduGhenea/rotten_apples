"""Video types (strategies), discovered from the modules in this package.

Each module defines `STRATEGY`, an instance of strategies.base.Strategy. Nothing else needs
registering: the engine scores every song segment with every strategy in one pass and the
app shows one tab per strategy.
"""

from __future__ import annotations

import importlib
import pkgutil
from functools import cache

from strategies.base import Strategy


@cache
def all_strategies() -> tuple[Strategy, ...]:
    found = []
    for mod in pkgutil.iter_modules(__path__):
        if mod.name == "base":
            continue
        module = importlib.import_module(f"{__name__}.{mod.name}")
        strategy = getattr(module, "STRATEGY", None)
        if isinstance(strategy, Strategy):
            found.append(strategy)
    return tuple(sorted(found, key=lambda s: (s.order, s.id)))


def get(strategy_id: str) -> Strategy:
    for s in all_strategies():
        if s.id == strategy_id:
            return s
    raise KeyError(strategy_id)
