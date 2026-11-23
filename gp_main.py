"""gp_main.py

Genetic programming baseline for the AESAT loop: the same benchmark, score,
baseline, seed and run folder as heureka_optimization_main.py, but the
formulas come from tree GP instead of LLM calls.

Asynchronous steady-state GP with one measurement at a time (as the LLM loop),
until a deadline:
- generation 0: the default formula, the seed's formulas, then random trees
  (ramped half-and-half) until POPULATION_SIZE individuals with distinct
  branching orders exist, or INIT_SHARE of the run is over. Random formulas
  mostly time out on the hard queries, so filling the population with them
  alone would take hours; the slots still free are filled by children;
- then one child at a time (gp_operators.make_child). A child whose formula or
  order was seen before is not measured (order_cache), an invalid one neither;
  a measurement stops early once the child cannot beat the population's worst,
  or after more than MAX_FAILURES timeouts or errors; the queries are measured
  hardest first (by the baseline's backtracks), so a bad formula fails early;
  a fully measured child replaces the worst if it is better;
- every POPULATION_SIZE measurements count as one generation for the dashboard;
- after STAGNATION measurements without a new best, or REPEAT_LIMIT children in
  a row that repeat a formula, the worst IMMIGRANT_SHARE of the population is
  replaced by new random formulas.

A formula seen before costs nothing and is not logged as a candidate, only
counted (n_repeats in generation_finished): a converged population produces
thousands of them per second.

Usage (in the container, in /work/aesat):
    python gp_main.py [seed.json] [--hours 16]

Author: Sandra Hoffmann
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path

from benchmark import load_baseline, load_queries, measure_query, query_ratio, query_record
from gp_operators import MAX_DEPTH, MAX_SIZE, RATES, make_child
from gp_tree import (CONST_LOG10, DEG_WEIGHT, EXPONENTS, PATH_ALPHA, PATH_DEPTH, Node, parse,
                     random_tree, size, to_prefix)
from heureka_optimization_main import (BENCHMARK, DEFAULT_HEURISTIC, DEFAULT_IDEA, RESULTS,
                                       SOLVER_CMD, ProgressLog, known_candidates, load_seed,
                                       seed_basis, seed_mismatch, write_generation)
from order_cache import OrderCache
from population import Candidate, formula_key

TASK = "DC-PR"
TIMEOUT = 30                # seconds per query, as in the LLM loop
HOURS = 16.0                # default deadline
POPULATION_SIZE = 30
TOURNAMENT_SIZE = 3
INIT_DEPTHS = (2, 5)        # ramped half-and-half
INIT_SHARE = 0.1            # share of the run in which random trees fill the population
STAGNATION = 3 * POPULATION_SIZE    # measurements without a new best before immigrants
IMMIGRANT_SHARE = 0.1
REPEAT_LIMIT = 500          # children in a row that only repeat known formulas: immigrants
CAPPING = True              # stop a measurement once the child cannot beat the worst
MAX_FAILURES = 3            # more timeouts or errors than this stop a measurement (not for seeds)
RNG_SEED = 42
WORKERS = 1                 # measurements at a time; the LLM loop measures one at a time

_active_log = None


class GP:
    """State of one GP run: candidates, population, caches, counters."""

    def __init__(self, run_dir: Path, queries, baseline: dict, rng: random.Random,
                 log: ProgressLog, capping: bool):
        self.run_dir = run_dir
        # hardest first: a bad formula fails there soonest. The geometric mean does
        # not depend on the order, so the score is the same as in the LLM loop.
        self.queries = sorted((q for q in queries if q.name in baseline),
                              key=lambda q: -baseline[q.name]["backtracks"])
        self.baseline = baseline
        self.rng = rng
        self.log = log
        self.capping = capping
        self.orders = OrderCache(queries, baseline, TASK)
        self.next_id = 1
        self.population: dict[int, tuple[Candidate, Node]] = {}
        self.by_formula: dict[str, Candidate] = {}     # formula_key -> first candidate
        self.invalid: dict[str, str] = {}              # formula_key -> reason
        self.capped_orders: dict[str, int] = {}        # order key -> id of the capped candidate
        # best ratio reached per query so far, for capping; the default has ratio 1
        self.best_ratio = {q.name: 1.0 for q in self.queries}
        self.best: Candidate | None = None
        self.measured = 0                              # fully measured candidates
        self.epoch_start = 0                           # self.measured when the generation began
        self.since_best = 0
        self.generation = 0
        self.epoch: list[Candidate] = []               # candidates of the current generation
        self.seen: set[str] = set()                    # formula_key of every candidate so far
        self.repeats = 0                               # repeats in the current generation
        self.repeats_in_a_row = 0

    # --- candidates -----------------------------------------------------------

    def new_candidate(self, formula: str, origin: str, parents=None, kind=None,
                      idea: str = "", rationale=None) -> Candidate:
        c = Candidate(id=self.next_id, generation=self.generation, origin=origin,
                      parents=list(parents or []), idea=idea, formula=formula, attempts=[],
                      score=None, wrong_answers=None, errors=None, kind=kind,
                      rationale=rationale)
        self.next_id += 1
        self.epoch.append(c)
        return c

    def fresh(self, formula: str) -> bool:
        """True the first time a formula comes up; a repeat is only counted."""
        key = formula_key(formula)
        if key in self.seen:
            self.repeats += 1
            self.repeats_in_a_row += 1
            return False
        self.seen.add(key)
        self.repeats_in_a_row = 0
        return True

    def worst(self) -> Candidate | None:
        if len(self.population) < POPULATION_SIZE:
            return None
        return min((c for c, _ in self.population.values()), key=lambda c: c.score)

    # --- checking and measuring -------------------------------------------------

    def check(self, c: Candidate) -> str | None:
        """Decide whether `c` has to be measured. Returns its order key if so;
        otherwise None, with the copied score or the reason in `c`."""
        key = formula_key(c.formula)
        if key in self.invalid:
            c.attempts = [{"formula": c.formula, "error": self.invalid[key]}]
            self.log.event("candidate_invalid", candidate_id=c.id, reason=self.invalid[key])
            return None
        original = self.by_formula.get(key)
        if original is not None:
            self.copy_result(c, original)
            return None
        order, reason = self.orders.key(c.formula)
        if order is None:
            self.invalid[key] = reason
            c.attempts = [{"formula": c.formula, "error": reason}]
            self.log.event("candidate_invalid", candidate_id=c.id, reason=reason)
            return None
        same = self.orders.lookup(order)
        if same is not None:
            self.copy_result(c, same)
            return None
        if order in self.capped_orders:
            c.duplicate_of = self.capped_orders[order]
            self.log.event("candidate_duplicate", candidate_id=c.id, duplicate_of=c.duplicate_of,
                           capped=True)
            return None
        return order

    def copy_result(self, c: Candidate, original: Candidate) -> None:
        """`c` makes the same search as `original`: its results are copied."""
        c.score, c.wrong_answers, c.errors = original.score, original.wrong_answers, original.errors
        if original.origin == "known":
            c.known_from = original.known_from
            self.log.event("candidate_known", candidate_id=c.id, known_from=original.known_from,
                           score=original.score, errors=original.errors,
                           wrong_answers=original.wrong_answers)
        else:
            c.duplicate_of = original.id
            self.log.event("candidate_duplicate", candidate_id=c.id, duplicate_of=original.id)

    def measure(self, c: Candidate, order: str, cap: bool, max_failures: int | None = MAX_FAILURES) -> bool:
        """Measure `c` query by query, as calculate_candidate_score does. With
        `cap`, stop as soon as even the best ratio reached so far on every
        remaining query could not lift it above the population's worst; with
        `max_failures`, after more timeouts or errors than that.
        Returns True if `c` was measured fully."""
        if not self.capping:
            max_failures = None
        worst = self.worst() if cap and self.capping else None
        threshold = None if worst is None else len(self.queries) * math.log(worst.score)
        self.log.event("measure_started", candidate_id=c.id, origin=c.origin)
        start = time.perf_counter()
        logsum, wrong, errors, per_query = 0.0, 0, 0, []
        for i, query in enumerate(self.queries):
            result = measure_query(query, TASK, c.formula, SOLVER_CMD, TIMEOUT)
            entry = self.baseline[query.name]
            ratio, failure = query_ratio(result, entry)
            errors += failure == "error"
            wrong += failure == "wrong"
            logsum += math.log(ratio)
            per_query.append(query_record(query.name, result, entry["backtracks"], ratio))
            reason = None
            if max_failures is not None and errors > max_failures:
                reason = "failures"
            elif threshold is not None:
                bound = logsum + sum(math.log(self.best_ratio[q.name]) for q in self.queries[i + 1:])
                if bound < threshold:
                    reason = "bound"
            if reason is not None:
                self.capped_orders[order] = c.id
                self.log.event("candidate_capped", candidate_id=c.id, reason=reason,
                               seconds=round(time.perf_counter() - start, 3),
                               n_measured=i + 1, n_queries=len(self.queries), errors=errors,
                               worst_id=worst.id if worst else None,
                               worst_score=worst.score if worst else None)
                print(f"  [{c.id}] {c.kind or c.origin}: capped ({reason}) after {i + 1} queries  {c.formula}")
                self.since_best += 1        # a stopped child is no progress either
                return False
        c.score = math.exp(logsum / len(self.queries))
        c.wrong_answers, c.errors = wrong, errors
        with (self.run_dir / "queries.jsonl").open("a") as fh:
            for record in per_query:
                fh.write(json.dumps({"candidate_id": c.id, **record}) + "\n")
        for record in per_query:
            self.best_ratio[record["query"]] = max(self.best_ratio[record["query"]], record["ratio"])
        self.by_formula[formula_key(c.formula)] = c
        self.orders.add(order, c)
        self.measured += 1
        self.log.event("candidate_measured", candidate_id=c.id,
                       seconds=round(time.perf_counter() - start, 3), score=c.score,
                       wrong_answers=wrong, errors=errors)
        print(f"  [{c.id}] {c.kind or c.origin} {c.score:.4f} ({wrong} wrong, {errors} failed)  {c.formula}")
        if self.best is None or c.score > self.best.score:
            self.best = c
            self.since_best = 0
            print(f"  new best: {c.score:.4f}")
        else:
            self.since_best += 1
        return True

    # --- the population ---------------------------------------------------------

    def add(self, c: Candidate, tree: Node) -> None:
        self.population[c.id] = (c, tree)

    def offer(self, c: Candidate, tree: Node) -> None:
        """A measured child fills a free slot, or replaces the worst individual
        if it is better."""
        worst = self.worst()
        if worst is None:
            self.add(c, tree)
        elif c.score > worst.score:
            del self.population[worst.id]
            self.add(c, tree)

    def random_valid(self, origin: str, depths) -> tuple[Candidate, Node, str] | None:
        """A random tree, drawn until it is valid and has an order not seen yet;
        each draw is written to the log like any candidate."""
        for i in itertools.count():
            d = depths[i % len(depths)]
            method = "full" if (i // len(depths)) % 2 == 0 else "grow"
            tree = random_tree(self.rng, d, method)
            if not self.fresh(to_prefix(tree)):
                continue
            c = self.new_candidate(to_prefix(tree), origin, kind=method)
            order = self.check(c)
            if order is not None:
                return c, tree, order

    def immigrants(self) -> None:
        """Replace the worst IMMIGRANT_SHARE of the population by new random
        formulas, measured fully whatever their score."""
        n = max(1, round(IMMIGRANT_SHARE * POPULATION_SIZE))
        print(f"no new best for {self.since_best} measurements, {self.repeats_in_a_row} repeats "
              f"in a row: {n} immigrant(s)")
        self.log.event("immigrants", n=n, since_best=self.since_best,
                       repeats_in_a_row=self.repeats_in_a_row)
        depths = list(range(INIT_DEPTHS[0], INIT_DEPTHS[1] + 1))
        for _ in range(n):
            # drawn until one is measured fully, so the population keeps its size
            while True:
                c, tree, order = self.random_valid("immigrant", depths)
                if self.measure(c, order, cap=False):
                    break
            worst = min((x for x, _ in self.population.values()), key=lambda x: x.score)
            if worst.id != self.best.id:
                del self.population[worst.id]
            self.add(c, tree)
        self.since_best = 0
        self.repeats_in_a_row = 0

    def next_generation_if_due(self) -> None:
        """After POPULATION_SIZE measurements, close the generation and open the next."""
        if self.measured - self.epoch_start < POPULATION_SIZE:
            return
        self.finish_generation()
        self.generation += 1
        self.log.generation = self.generation
        self.log.event("generation_started")
        print(f"\n=== generation {self.generation} ===")

    def finish_generation(self) -> None:
        """Write the generation's candidates and population for the dashboard."""
        write_generation(self.run_dir, self.generation, None, self.epoch, None)
        scores = [c.score for c, _ in self.population.values()]
        self.log.event("generation_finished", n_candidates=len(self.epoch), n_repeats=self.repeats,
                       best_score=max(scores) if scores else None,
                       run_best_id=self.best.id if self.best else None,
                       population=sorted(self.population))
        self.epoch = []
        self.epoch_start = self.measured
        self.repeats = 0


def write_config(run_dir: Path, seed: dict | None, seed_path, mismatch, hours: float,
                 capping: bool, rng_seed: int, started: str) -> None:
    (run_dir / "config.json").write_text(json.dumps({
        "started": started,
        "method": "gp",
        "benchmark": str(BENCHMARK),
        "task": TASK,
        "solver_cmd": SOLVER_CMD,
        "timeout_s": TIMEOUT,
        "deadline_hours": hours,
        "workers": WORKERS,
        "population_size": POPULATION_SIZE,
        "tournament_size": TOURNAMENT_SIZE,
        "rates": RATES,
        "max_depth": MAX_DEPTH,
        "max_size": MAX_SIZE,
        "init_depths": list(INIT_DEPTHS),
        "init_share": INIT_SHARE,
        "stagnation": STAGNATION,
        "immigrant_share": IMMIGRANT_SHARE,
        "capping": capping,
        "max_failures": MAX_FAILURES if capping else None,
        "query_order": "baseline backtracks, descending",
        "exponents": list(EXPONENTS),
        "const_log10": list(CONST_LOG10),
        "deg_weight": list(DEG_WEIGHT),
        "path_depth": list(PATH_DEPTH),
        "path_alpha": list(PATH_ALPHA),
        "seed": rng_seed,
        "seed_name": seed["name"] if seed else None,
        "seed_file": str(seed_path) if seed else None,
        "seed_created_from": seed["created_from"] if seed else [],
        "seed_known": 0 if (not seed or mismatch) else len(seed["known"]),
    }, indent=2))


def main() -> None:
    global _active_log
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seed", nargs="?", type=Path, help="seed file; without one, the default formula only")
    ap.add_argument("--hours", type=float, default=HOURS, help="deadline in hours")
    ap.add_argument("--no-capping", action="store_true", help="measure every child fully")
    ap.add_argument("--rng-seed", type=int, default=RNG_SEED)
    args = ap.parse_args()

    started = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    deadline = time.monotonic() + args.hours * 3600
    rng = random.Random(args.rng_seed)

    seed, seed_path, mismatch = None, None, []
    if args.seed is not None:
        seed_path = args.seed
        if not seed_path.is_absolute() and not seed_path.exists():
            seed_path = Path(__file__).resolve().parent / seed_path
        seed = load_seed(seed_path)
        mismatch = seed_mismatch(seed, BENCHMARK, TASK, SOLVER_CMD, TIMEOUT)

    run_dir = RESULTS / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_config(run_dir, seed, seed_path, mismatch, args.hours, not args.no_capping, args.rng_seed, started)
    if seed is not None:
        (run_dir / "seed.json").write_text(json.dumps(seed, indent=2))

    log = ProgressLog(run_dir)
    _active_log = log
    log.event("run_started")

    queries = load_queries(BENCHMARK)
    start = time.perf_counter()
    baseline = load_baseline(BENCHMARK, TASK, SOLVER_CMD, TIMEOUT)
    log.event("baseline_loaded", seconds=round(time.perf_counter() - start, 3),
              n_queries=len(queries), n_baseline=len(baseline))
    (run_dir / "baseline.json").write_text(json.dumps({
        "task": TASK, "template": SOLVER_CMD, "n_queries": len(queries), "baseline_values": baseline,
    }, indent=2))

    gp = GP(run_dir, queries, baseline, rng, log, capping=not args.no_capping)

    # generation 0: the default (1.0 by definition, not measured), the seed's
    # formulas (measured), then random trees until the population is full
    print("=== generation 0 ===")
    default = Candidate(id=0, generation=0, origin="default", parents=[], idea=DEFAULT_IDEA,
                        formula=DEFAULT_HEURISTIC, attempts=[], score=1.0, wrong_answers=0, errors=0)
    gp.epoch.append(default)
    order, reason = gp.orders.key(DEFAULT_HEURISTIC)
    if order is None:
        raise RuntimeError(f"the default formula has no order: {reason}")
    gp.orders.add(order, default)
    gp.by_formula[formula_key(DEFAULT_HEURISTIC)] = default
    gp.add(default, parse(DEFAULT_HEURISTIC))
    gp.seen.add(formula_key(DEFAULT_HEURISTIC))
    gp.best = default

    if seed is not None:
        for entry in [seed["heuristic"]] + list(seed["population"]):
            if not gp.fresh(entry["formula"]):
                continue
            c = gp.new_candidate(entry["formula"], "seed", idea=entry.get("idea") or "",
                                 rationale=seed_basis(entry))
            order = gp.check(c)
            if order is None and c.score is None and c.duplicate_of is None:
                raise RuntimeError(f"seed formula is invalid: {c.formula}: {c.attempts}")
            if order is not None and gp.measure(c, order, cap=False, max_failures=None):
                gp.add(c, parse(c.formula))
        if mismatch:
            log.event("seed_known_ignored", differs_in=mismatch)
        else:
            # after the seed's own formulas, so these are measured again
            loaded = 0
            for k in known_candidates(seed):
                key = formula_key(k.formula)
                if key not in gp.by_formula:
                    gp.by_formula[key] = k
                    loaded += 1
            log.event("seed_loaded", seed=seed["name"], known=loaded)

    depths = list(range(INIT_DEPTHS[0], INIT_DEPTHS[1] + 1))
    init_deadline = time.monotonic() + INIT_SHARE * args.hours * 3600
    drawn_before = gp.next_id
    while len(gp.population) < POPULATION_SIZE and time.monotonic() < min(init_deadline, deadline):
        c, tree, order = gp.random_valid("random", depths)
        if gp.measure(c, order, cap=False):
            gp.add(c, tree)
    log.event("init_finished", population=len(gp.population), candidates=gp.next_id - drawn_before,
              filled_by_children=POPULATION_SIZE - len(gp.population))
    print(f"random start: {len(gp.population)} individuals; {POPULATION_SIZE - len(gp.population)} "
          f"slots left for children")
    gp.finish_generation()

    # steady state until the deadline
    gp.generation = 1
    log.generation = 1
    log.event("generation_started")
    print("\n=== generation 1 ===")
    while time.monotonic() < deadline:
        individuals = list(gp.population.values())
        child = make_child(individuals, rng, score=lambda ind: ind[0].score, tree=lambda ind: ind[1],
                           ident=lambda ind: ind[0].id, nodes=lambda ind: size(ind[1]),
                           k=TOURNAMENT_SIZE)
        if gp.fresh(to_prefix(child.tree)):
            c = gp.new_candidate(to_prefix(child.tree), child.origin, parents=child.parents, kind=child.kind)
            order = gp.check(c)
            if order is not None and gp.measure(c, order, cap=True):
                gp.offer(c, child.tree)
            gp.next_generation_if_due()
        stuck = gp.since_best >= STAGNATION or gp.repeats_in_a_row >= REPEAT_LIMIT
        if stuck and time.monotonic() < deadline:
            gp.immigrants()
            gp.next_generation_if_due()

    gp.finish_generation()
    print(f"\nbest: id {gp.best.id}, score {gp.best.score}\n{gp.best.formula}\nrecords in {run_dir}")
    log.event("run_finished", best_id=gp.best.id, best_score=gp.best.score, measured=gp.measured)


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        # a crash or Ctrl+C still reaches the log, so the dashboard can tell an
        # aborted run from one that is still going
        if _active_log is not None:
            _active_log.event("run_failed", error=repr(e))
        raise