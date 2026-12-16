#!/usr/bin/env python3
"""benchmark.py.py

Short description of this script.

Usage:
    python benchmark.py.py [options]

Created: 12.10.26
Author: Sandra Hoffmann
"""
import json
from pathlib import Path
from dataclasses import dataclass
from statistics import mean

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import inf
from tqdm import tqdm

from measure_solver import run_once

# parallel solver calls when a candidate is measured; each query is its own
# heureka process, so threads only wait on subprocesses. Shared by the LLM loop
# and GP, so both measure equally fast.
WORKERS = 3
# a measurement stops after more timeouts or errors than this (10 % of a
# 100-query benchmark); shared by the LLM loop and GP. Seeds are exempt.
MAX_FAILURES = 30


@dataclass
class Query:
    af_path: Path
    arg: int
    name: str


def load_queries(path:Path)->list[Query]:
    #load af files from path
    af_paths = sorted(path.glob("*.af"))
    if len(af_paths) == 0:
        raise FileNotFoundError(f"No af files found in {path}")
    queries = []
    for af_path in af_paths:
        arg_path = af_path.with_suffix(".arg")
        if arg_path.exists():
            try:
                arg = int(arg_path.read_text().strip())
            except ValueError:
                print(f"Could not parse {arg_path}. Please check file contents. File {af_path} is skipped")
                continue
        else:
            raise FileNotFoundError(f"No arg file found for {af_path}")
        queries.append(Query(af_path, arg, af_path.stem))
    return queries


def measure_query(query: Query, task, heuristic, template: str, timeout):
    if "-d 1" not in template:
        raise ValueError(f"Template {template} needs to have debug mode active")
    run_result = run_once(template, query.af_path, task, query.arg, timeout, heuristic)
    # wall clock of the solver call, kept for every outcome so the per-query log
    # shows how close a query came to the timeout
    result = {'runtime_s': run_result.get('runtime_s')}
    if run_result.get('timed_out'):
        result['backtracks'] = inf
        result['timed_out'] = True
        result['accepted'] = None
        result['error'] = None
        return result

    if run_result.get('returncode') != 0:
        result['backtracks'] = inf
        result['timed_out'] = False
        result['accepted'] = None
        # the log also carries the header line and the messages that only pass the
        # failure upwards; the first Fail: line names the cause
        result['error'] = [l for l in run_result.get('log', []) if l.startswith("Fail:")]
        return result

    out = run_result.get('out')
    if not out:
        raise ValueError(
            f"Solver returned 0 but produced no output for {query.af_path}. Log: "
            f"{run_result.get('log')}"
        )

    answer = out[0].replace("[", "").replace("]", "").strip()
    if answer == 'NO':
        result['accepted'] = False
    elif answer == 'YES':
        result['accepted'] = True
    else:
        raise ValueError(
            f"Unexpected answer for {query.af_path}. Check solver adheres to ICCMA "
            f"Format and outputs acceptance status first"
        )

    result['backtracks'] = run_result['metrics']['backtracks']
    result['timed_out'] = False
    result['error'] = None
    return result

def measure_baseline(benchmark:list[Query], task, template:str, timeout):
    results = {}
    skipped = 0
    for query in tqdm(benchmark):
        query_measure = {}
        full_result = measure_query(query, task, None, template, timeout)
        if full_result.get('timed_out') or full_result.get('error') is not None:
            skipped += 1
            continue
        query_measure['accepted'] = full_result.get('accepted')
        query_measure['backtracks'] = full_result.get('backtracks')
        results[query.name] = query_measure
    if results == {}:
        raise ValueError("All queries timed out or produced an error.")
    if skipped > 0:
        print(f"{skipped} out of {len(benchmark)} queries skipped due to timeout or solver error")
    return results

def load_baseline(path: Path, task: str, template: str, timeout) -> dict:
    """The baseline measurements for `task`, from disk if they are already there
    and were taken with the same template, otherwise measured and written out.

    One file per benchmark folder holds one entry per task, so measuring DC-PR
    does not discard an earlier DS-PR run.
    """
    baseline_file = path / "baseline.json"
    try:
        with baseline_file.open() as fh:
            stored = json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        stored = {"benchmark_path": str(path)}

    entry = stored.get(task)
    if entry is not None and entry["template"] == template:
        return entry["baseline_values"]

    queries = load_queries(path)
    baseline = measure_baseline(queries, task, template, timeout)
    stored[task] = {"template": template, "baseline_values": baseline}
    with baseline_file.open("w") as fh:
        json.dump(stored, fh, indent=2)
    return baseline
def query_ratio(full_result: dict, baseline_entry: dict,
                wrong_answer_penalty=0.001, timeout_penalty=0.01) -> tuple[float, str | None]:
    """The ratio of one query and what went wrong, if anything: "error" for a
    timeout or solver failure, "wrong" for an answer different from the
    baseline's, None otherwise. Shared by calculate_candidate_score and the GP,
    so both score a query the same way."""
    # an aborted run has neither an answer nor a counter, so it is checked first
    if full_result.get('timed_out') or full_result.get('error') is not None:
        return timeout_penalty, "error"
    # a heuristic only changes the search order, so a different answer is a defect
    if full_result.get('accepted') != baseline_entry['accepted']:
        return wrong_answer_penalty, "wrong"
    # +1 on both sides to avoid division by 0 errors if no backtracks occur
    return (baseline_entry['backtracks'] + 1) / (full_result.get('backtracks') + 1), None


@dataclass
class Measurement:
    """What measure_candidate found. score is None when the measurement was
    stopped (stopped names the reason): a stopped candidate has no score, so it
    can never be selected."""
    score: float | None
    wrong_answers: int
    errors: int
    per_query: list[dict]       # one record per measured query, hardest first
    n_queries: int              # queries compared against the baseline
    stopped: str | None = None  # "failures", or the reason stop_if gave


def hardest_first(queries: list[Query], baseline: dict) -> list[Query]:
    """The queries that have a baseline value, the one the default needed most
    backtracks on first: a bad formula fails there soonest. The geometric mean
    does not depend on the order."""
    return sorted((q for q in queries if q.name in baseline),
                  key=lambda q: -baseline[q.name]['backtracks'])


def measure_candidate(queries: list[Query], baseline: dict, heuristic: str, task, template,
                      timeout, max_failures: int | None = None, stop_if=None,
                      wrong_answer_penalty=0.001, timeout_penalty=0.01) -> Measurement:
    """Measure a heuristic on the queries, the same way for the LLM loop and GP.

    The queries are started hardest first, WORKERS at a time. The measurement
    stops once more than max_failures queries timed out or failed, or once
    stop_if (called with the ratios so far, query name -> ratio) returns a
    reason. Queries not started by then are skipped; running ones finish. A
    stopped measurement has no score.

    Per query the ratio of baseline backtracks to candidate backtracks; above 1
    means fewer backtracks than the default. A run that aborts or answers
    differently than the baseline gets a fixed bad ratio instead. The score is
    the geometric mean of the ratios.
    """
    todo = hardest_first(queries, baseline)
    if not todo:
        raise ValueError("No query could be compared against the baseline.")
    ratios, records = {}, {}
    wrong_answers = errors = 0
    stopped = None
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        # submitted hardest first, and the pool starts them in that order
        futures = {pool.submit(measure_query, q, task, heuristic, template, timeout): q
                   for q in todo}
        for future in tqdm(as_completed(futures), total=len(todo)):
            if future.cancelled():
                continue
            query = futures[future]
            result = future.result()
            entry = baseline[query.name]
            ratio, failure = query_ratio(result, entry, wrong_answer_penalty, timeout_penalty)
            ratios[query.name] = ratio
            errors += failure == "error"
            wrong_answers += failure == "wrong"
            records[query.name] = query_record(query.name, result, entry['backtracks'], ratio)
            if stopped is None:
                if max_failures is not None and errors > max_failures:
                    stopped = "failures"
                elif stop_if is not None:
                    stopped = stop_if(ratios)
                if stopped is not None:
                    # only calls not yet started can be cancelled; running ones finish
                    for f in futures:
                        f.cancel()

    per_query = [records[q.name] for q in todo if q.name in records]
    if stopped is not None:
        return Measurement(None, wrong_answers, errors, per_query, len(todo), stopped)
    score = math.exp(mean(math.log(r) for r in ratios.values()))
    return Measurement(score, wrong_answers, errors, per_query, len(todo))


def calculate_candidate_score(queries: list[Query], baseline: dict, heuristic: str,
                              task, template, timeout,
                              wrong_answer_penalty=0.001, timeout_penalty=0.01):
    """measure_candidate without a stop, as (score, wrong_answers, errors,
    per_query), for callers that need every query measured."""
    m = measure_candidate(queries, baseline, heuristic, task, template, timeout,
                          wrong_answer_penalty=wrong_answer_penalty,
                          timeout_penalty=timeout_penalty)
    return m.score, m.wrong_answers, m.errors, m.per_query


def query_record(name: str, full_result: dict, backtracks_baseline, ratio: float) -> dict:
    """One line of queries.jsonl. inf becomes None, since json.dumps would write
    Infinity, which is not valid JSON. The error is reduced to its first Fail:
    line, which names the cause."""
    backtracks = full_result.get('backtracks')
    error = full_result.get('error')
    if error is not None:
        error = error[0] if error else "solver failed without a Fail: line"
    return {
        'query': name,
        'baseline_backtracks': backtracks_baseline,
        'backtracks': None if backtracks == inf else backtracks,
        'ratio': ratio,
        'accepted': full_result.get('accepted'),
        'timed_out': full_result.get('timed_out'),
        'error': error,
        'runtime_s': full_result.get('runtime_s'),
    }