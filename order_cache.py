"""order_cache.py

The branching order a formula gives on every benchmark graph (heureka -d order),
for the GP: formulas with the same order on all graphs make the same search, so
only the first is measured. A formula whose values are NaN or infinite, or that
divides by zero, is invalid and never measured.

Author: Sandra Hoffmann
"""
import hashlib
from pathlib import Path

from measure_solver import run_once

ORDER_CMD = "heureka -p {task} -f {file} -H {heuristic} -d order"


def scored_graphs(queries, baseline: dict) -> list[Path]:
    """The graphs of the queries that are scored (those with a baseline value),
    each once and sorted, so the key does not depend on the query order."""
    return sorted({q.af_path for q in queries if q.name in baseline})


def order_on(graph: Path, formula: str, task: str, timeout: float = 10.0) -> tuple[list[str] | None, str | None]:
    """The argument IDs of `graph` in branching order, or None and the reason
    the formula is invalid there."""
    result = run_once(ORDER_CMD, graph, task, None, timeout, formula)
    if result["timed_out"]:
        return None, f"order timed out on {graph.name}"
    fails = [l for l in result["log"] if "Fail:" in l]
    if result["returncode"] != 0:
        return None, fails[0] if fails else f"exit {result['returncode']}"
    # heureka carries on after a division by zero, with the numerator unchanged
    if any("division by zero" in l for l in fails):
        return None, "Fail: division by zero"
    return result["out"], None


class OrderCache:
    """Order keys of the formulas seen so far, and the candidate first measured
    with each key."""

    def __init__(self, queries, baseline: dict, task: str):
        self.graphs = scored_graphs(queries, baseline)
        self.task = task
        self.first: dict[str, object] = {}

    def key(self, formula: str) -> tuple[str | None, str | None]:
        """The order key of `formula` over all scored graphs, or None and the
        reason it is invalid. Stops at the first graph where it fails."""
        digest = hashlib.sha1()
        for graph in self.graphs:
            order, reason = order_on(graph, formula, self.task)
            if order is None:
                return None, reason
            digest.update(graph.name.encode() + b":" + " ".join(order).encode() + b"|")
        return digest.hexdigest(), None

    def lookup(self, key: str):
        """The candidate measured first with this order, or None."""
        return self.first.get(key)

    def add(self, key: str, candidate) -> None:
        """Remember `candidate` as the measured one for `key`, unless one is known."""
        self.first.setdefault(key, candidate)