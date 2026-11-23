from pathlib import Path
from dataclasses import asdict

import json
import re
import random
import string
import sys
import time
from datetime import datetime

from benchmark import load_queries, load_baseline, calculate_candidate_score, Query
from config import Config
from file_utils import read_file
from llm_api import GPTCallAPI
from measure_solver import run_once
from population import (Candidate, summary_line, format_tried, fitness, prune,
                        formula_key, structure_signature, add_to_pool,
                        DEFAULT_INNOVATION)

EXECUTION_START_TIME = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
MINI_AF = Path(__file__).resolve().parent / "test_instance.af"
#BENCHMARK = Path("/work/data/G2IO_heureka_dcpr/benchmark_PR_DC_20261016_120429_1_arg_per_graph")
BENCHMARK = Path("/work/data/WS_k4_heureka_dcpr/benchmark_PR_DC_20261109_094228")

RESULTS = Path(__file__).resolve().parent / "work" / "results"
# next to this script, so the loop works from any working directory (PyCharm,
# docker exec, another folder)
PROMPTS = Path(__file__).resolve().parent / "prompt_af"
SEEDS = Path(__file__).resolve().parent / "seeds"
# the starting point of a run: generation 0, tips for the idea model and the
# formulas known from earlier runs; a path given on the command line wins
SEED_FILE = SEEDS / "seed_run_20261120_205404.json"
SOLVER_CMD = "heureka -p {task} -f {file} -H {heuristic} -a {arg} -d 1"

GENERATIONS = 10            # a seed is distilled after this many generations
N_VARIANTS = 4              # neighbours of the base formula per generation
N_COUNTER = 1               # of these, how many invert the idea to test its merit
COUNTER_MIN_EFFECT = 0.1    # share of queries a counter must change to count as a test
N_REFERENCES = 5            # measured formulas shown to the formula and fidelity models
POPULATION_SIZE = 4         # crossover pool carried from one generation to the next
CROSSOVER_ROUNDS = 2        # per generation; each costs one measurement per hybrid
MAX_TRIES = 5              # per idea; a formula that fails twice is suspect anyway
SEED = 42                  # the fitness has a random term; without this no run repeats

# the solver's own heuristic for every semantics except ST; it is generation 0 and
# the reference every score is relative to, so its score is 1.0 by definition
DEFAULT_HEURISTIC = "+ * scc 1000 * -1 * outpath inpath"
DEFAULT_IDEA = ("Weight the SCC ordering very strongly, then subtract the product "
                "of incoming and outgoing path counts, so that arguments in early "
                "components come first and, within a component, those that are "
                "neither deeply reached nor far-reaching are preferred.")
FIRST_ANALYSIS = ("No candidate has been tried yet. The starting point is the "
                  "solver's default heuristic.")

# the progress log of the running loop; set in main so that a crash can still be
# logged from the __main__ block
_active_log = None


class ProgressLog:
    """progress.jsonl: one line per event, appended at once, so the dashboard can
    follow a generation before its file is written. Every line carries a
    timestamp and the current generation."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / "progress.jsonl"
        self.generation = 0

    def event(self, name: str, **fields) -> None:
        # with the UTC offset, so the dashboard can show local time whatever
        # time zone the container runs in
        line = {"ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "generation": self.generation, "event": name, **fields}
        with self.path.open("a") as fh:
            fh.write(json.dumps(line) + "\n")


class TimedAPI:
    """A model client that logs every generate call with its role, model and
    duration. Used for the time and call count per role in the dashboard."""

    def __init__(self, api, role: str, log: ProgressLog):
        self.api = api
        self.role = role
        self.log = log
        self.config = api.config

    def generate(self, prompt: str) -> str:
        start = time.perf_counter()
        try:
            response = self.api.generate(prompt)
        except Exception as e:
            self.log.event("llm_call", role=self.role, model=self.config.model_name,
                           seconds=round(time.perf_counter() - start, 3),
                           ok=False, error=repr(e))
            raise
        self.log.event("llm_call", role=self.role, model=self.config.model_name,
                       seconds=round(time.perf_counter() - start, 3), ok=True,
                       prompt_chars=len(prompt), response_chars=len(response or ""))
        return response


LABELS = ("EXPRESSION:", "PARENTS:", "CANNOT TRANSLATE:", "KIND:", "RATIONALE:")
LIST_MARKER = re.compile(r"^(?:\d+[.)]|[-*•])\s+")


def _clean(line: str) -> str:
    """A response line without surrounding whitespace and bold markers, which
    models like to put around the labels. A list marker ("1.", "2)", "-") is
    removed only in front of a label, since a formula itself can start with
    "* "."""
    line = line.strip().replace("**", "")
    marker = LIST_MARKER.match(line)
    if marker and line[marker.end():].startswith(LABELS):
        line = line[marker.end():]
    return line


def _value_after_label(lines: list[str], index: int, label: str) -> tuple[str | None, int]:
    """The value belonging to the label on lines[index], and the index of the
    line it was taken from.

    The value is the text after the label on the same line or, if that is
    empty, the next line with content. Code fences are skipped, and inline
    backticks are removed. None if the next content is another label or the
    response ends first.
    """
    same = _clean(lines[index])[len(label):].strip().strip("`").strip()
    if same:
        return same, index
    for j in range(index + 1, len(lines)):
        line = _clean(lines[j])
        if line.startswith("```"):
            continue
        line = line.strip("`").strip()
        if not line:
            continue
        if line.startswith(LABELS):
            return None, index
        return line, j
    return None, index


def extract_expressions(response: str) -> list[str]:
    """Every formula after an EXPRESSION: label, on the same or the next line.
    Empty when the model did not answer in the expected format, which also
    covers CANNOT TRANSLATE."""
    lines = response.splitlines()
    out = []
    for i, raw in enumerate(lines):
        if not _clean(raw).startswith("EXPRESSION:"):
            continue
        formula, _ = _value_after_label(lines, i, "EXPRESSION:")
        if formula:
            out.append(formula)
    return out


def extract_cannot_translate(response: str) -> str | None:
    """The reason after a CANNOT TRANSLATE: label, or None if the response has
    none. Separates a deliberate refusal from a response in the wrong format."""
    lines = response.splitlines()
    for i, raw in enumerate(lines):
        if _clean(raw).startswith("CANNOT TRANSLATE:"):
            reason, _ = _value_after_label(lines, i, "CANNOT TRANSLATE:")
            return reason or ""
    return None


def missing_expression_error(response: str, default: str) -> str:
    """The error recorded when a response holds no formula: the model's refusal
    if it gave one, otherwise `default`."""
    reason = extract_cannot_translate(response)
    if reason is None:
        return default
    return f"CANNOT TRANSLATE: {reason}".rstrip()


def extract_hybrids(response: str) -> list[tuple[list[int], str, str]]:
    """Every (parents, rationale, formula) block from a crossover response.

    The rationale is the last non-empty line before PARENTS; it becomes the
    hybrid's idea, which is what the analysis model later reads.
    """
    lines = response.splitlines()
    out = []
    parents: list[int] = []
    rationale = ""
    last_line = ""
    skip_until = -1         # index of a formula line already taken by a label

    for i, raw in enumerate(lines):
        if i <= skip_until:
            continue
        line = _clean(raw)
        if line.startswith("PARENTS:"):
            parents = []
            for part in line[len("PARENTS:"):].split(","):
                part = part.strip()
                if part.lstrip("-").isdigit():
                    parents.append(int(part))
            rationale = last_line
        elif line.startswith("EXPRESSION:"):
            formula, used = _value_after_label(lines, i, "EXPRESSION:")
            skip_until = used
            if formula:
                out.append((parents, rationale, formula))
            parents, rationale = [], ""
        elif line:
            last_line = line
    return out


def extract_variants(response: str) -> list[tuple[str | None, str, str]]:
    """Every (kind, rationale, formula) block from a variation response.

    kind is "refine" or "counter", None if the model wrote something else. The
    rationale may run over several lines; it ends at the EXPRESSION label.
    """
    lines = response.splitlines()
    out = []
    kind, rationale = None, []
    in_rationale = False
    skip_until = -1
    for i, raw in enumerate(lines):
        if i <= skip_until:
            continue
        line = _clean(raw)
        if line.startswith("KIND:"):
            value = line[len("KIND:"):].strip().lower()
            kind = "counter" if value.startswith("counter") else (
                "refine" if value.startswith("refine") else None)
            rationale, in_rationale = [], False
        elif line.startswith("RATIONALE:"):
            value, used = _value_after_label(lines, i, "RATIONALE:")
            rationale = [value] if value else []
            skip_until = used
            in_rationale = True
        elif line.startswith("EXPRESSION:"):
            formula, used = _value_after_label(lines, i, "EXPRESSION:")
            skip_until = used
            if formula:
                out.append((kind, " ".join(rationale).strip(), formula))
            kind, rationale, in_rationale = None, [], False
        elif in_rationale and line:
            rationale.append(line)
    return out


def parse_innovation(response: str) -> dict[int, float]:
    """The <id>,<rating> lines of an innovation response. Unparseable lines are
    skipped; the caller substitutes the middle of the scale for what is missing."""
    out = {}
    for raw in response.splitlines():
        line = raw.strip()
        if "," not in line:
            continue
        left, _, right = line.partition(",")
        left, right = left.strip(), right.strip()
        if not left.isdigit():
            continue
        try:
            out[int(left)] = float(right)
        except ValueError:
            continue
    return out


def parse_fidelity(response: str) -> tuple[str | None, str]:
    """The verdict ("OK" or "MISMATCH") and reason of a fidelity response.

    The verdict is None when the model did not answer in the expected format.
    The last VERDICT line counts, since the analysis steps come before it.
    """
    verdict, reason_lines, in_reason = None, [], False
    for raw in response.splitlines():
        line = raw.strip().replace("**", "")      # models like to bold the labels
        if line.startswith("VERDICT:"):
            value = line[len("VERDICT:"):].strip().upper()
            if value.startswith("OK"):
                verdict = "OK"
            elif value.startswith("MISMATCH"):
                verdict = "MISMATCH"
            else:
                verdict = None
            reason_lines, in_reason = [], False
        elif line.startswith("REASON:"):
            reason_lines = [line[len("REASON:"):].strip()]
            in_reason = True
        elif in_reason and line:
            reason_lines.append(line)
    return verdict, " ".join(reason_lines).strip()


def check_fidelity(api, prompt: str, idea: str, formula: str) -> tuple[str | None, str, str]:
    """Whether `formula` implements `idea`, judged by a separate model call.

    Returns (verdict, reason, raw response). An API failure gives verdict None,
    so an outage of the checker cannot end the run.
    """
    try:
        response = api.generate(prompt.format(idea=idea, formula=formula))
    except Exception as e:
        print(f"fidelity check failed: {e}")
        return None, "", str(e)
    verdict, reason = parse_fidelity(response)
    if verdict == "MISMATCH" and not reason:
        reason = "The formula does not implement the idea; no reason was given."
    return verdict, reason, response


def format_population(pool: list[Candidate], with_idea: bool = True) -> str:
    """The population as the crossover and innovation prompts see it."""
    blocks = []
    for c in sorted(pool, key=lambda c: -c.score):
        block = f"id {c.id} | score {c.score:.4f} | {c.formula}"
        if with_idea:
            block += f"\n  idea: {c.idea}"
        blocks.append(block)
    return "\n\n".join(blocks)


def validate_heuristic(heuristic: str, task: str, template: str, timeout: int = 1) -> str | None:
    """The solver's complaint about `heuristic`, or None if it parses.

    Runs against a six-argument framework, so the search costs nothing and only
    the parser is exercised. Uses the same template as the measurement, so a
    broken template shows up here and not three hundred solver calls later.
    """
    probe = Query(MINI_AF, 1, "mini")
    result = run_once(template, probe.af_path, task, probe.arg, timeout, heuristic)

    # six arguments cannot take a second; a timeout here means something else is wrong
    if result.get("timed_out"):
        raise RuntimeError(f"Validation timed out for: {heuristic}")

    if result.get("returncode") != 0:
        return "\n".join(l for l in result.get("log", []) if l.startswith("Fail:"))
    return None


def format_references(tried: list[Candidate], best: Candidate, n: int = N_REFERENCES) -> str:
    """The best formula so far and the next best distinct measured formulas,
    appended to the idea for the formula and fidelity models. Ideas refer to
    earlier heuristics ("keep the best backbone"), which those models would
    otherwise have to guess."""
    rows, seen = [], set()
    for c in [best] + sorted((c for c in tried if c.formula and c.score is not None),
                             key=lambda c: -c.score):
        key = formula_key(c.formula)
        if key in seen:
            continue
        seen.add(key)
        label = "best so far" if c is best else f"candidate {c.id}"
        rows.append(f"{label} (score {c.score:.4f}): {c.formula}")
        if len(rows) >= n:
            break
    return ("REFERENCE FORMULAS (measured earlier in this run; when the idea refers to "
            "one of them, e.g. 'the best' or 'its backbone', this is the exact formula):\n"
            + "\n".join(rows))


def translate_idea(idea: str, api, first_prompt: str, repeat_prompt: str,
                   fidelity_api, fidelity_prompt: str,
                   task: str, template: str, generation: int, cid: int,
                   references: str = "", max_tries: int = MAX_TRIES) -> Candidate:
    """The idea as one formula (kind "base"), validated by the parser and then
    checked against the idea. A failed translation comes back with formula
    None, so the failure still reaches the log.

    Parser errors and fidelity mismatches share max_tries. A formula that still
    does not match the idea after the last try is dropped, since its idea text
    would mislead the crossover and analysis models.

    The models see the idea followed by `references`, so a part the idea takes
    from an earlier formula can be copied and checked exactly. The candidate
    keeps the plain idea.
    """
    task_idea = f"{idea.strip()}\n\n{references}" if references else idea
    response = api.generate(first_prompt.format(idea=task_idea))
    formulas = extract_expressions(response)

    def candidate(formula, attempts):
        return Candidate(id=cid, generation=generation, origin="variant", parents=[],
                         idea=idea, formula=formula, attempts=attempts, score=None,
                         wrong_answers=None, errors=None, kind="base")

    if not formulas:
        return candidate(None, [{"formula": None,
                                 "error": missing_expression_error(
                                     response, "no EXPRESSION: in response"),
                                 "response": response}])

    attempts = []
    current = formulas[0]
    for attempt_no in range(max_tries):
        error = validate_heuristic(current, task, template)
        attempt = {"formula": current, "error": error}
        attempts.append(attempt)

        if error is None:
            verdict, reason, check_response = check_fidelity(
                fidelity_api, fidelity_prompt, task_idea, current)
            attempt["fidelity"] = verdict
            if verdict == "OK":
                break
            if verdict is None:
                # checker gave no usable answer; keep the formula unchecked
                # rather than spend a try on the checker's failure
                attempt["fidelity_response"] = check_response
                break
            attempt["fidelity_reason"] = reason
            print(f"unfaithful formula: {current}\n{reason}")
            feedback = ("The formula parses, but it does not implement the "
                        "idea. " + reason)
        else:
            print(f"invalid formula: {current}\n{error}")
            feedback = error

        if attempt_no == max_tries - 1:
            current = None              # out of tries, last one still rejected
            break
        retry = api.generate(repeat_prompt.format(
            idea=task_idea, formula=current, errors_in_heuristic=feedback))
        fixed = extract_expressions(retry)
        if not fixed:
            attempts.append({"formula": None,
                             "error": missing_expression_error(
                                 retry, "no EXPRESSION: in retry response"),
                             "response": retry})
            current = None
            break
        current = fixed[0]

    return candidate(current, attempts)


def base_status(base: Candidate) -> str:
    """One log line on the idea's translation: accepted with its fidelity
    verdict, or why no formula came out."""
    last = base.attempts[-1] if base.attempts else {}
    tries = f"{len(base.attempts)} attempt(s)"
    if base.formula is not None:
        fidelity = {"OK": "fidelity OK", None: "fidelity not checked"}.get(last.get("fidelity"),
                                                                           "fidelity unclear")
        return f"base #{base.id}: formula accepted after {tries}, {fidelity}, measuring"
    if last.get("fidelity") == "MISMATCH":
        reason = f"fidelity mismatch: {last.get('fidelity_reason')}"
    else:
        reason = last.get("error") or "no formula"
    return f"base #{base.id}: no formula after {tries} ({reason}); no neighbours this generation"


def format_result(c: Candidate, stats: dict | None) -> dict:
    """The numbers of a measured candidate for the variation prompt."""
    s = stats or {}
    return {"score": f"{c.score:.4f}", "wrong_answers": c.wrong_answers,
            "wins": s.get("wins", "n/a"), "losses": s.get("losses", "n/a"),
            "timeouts": s.get("timeouts", c.errors), "n_queries": s.get("n", "n/a")}


def format_history(base: Candidate, tried: list[Candidate], limit: int = 20) -> str:
    """Formulas measured so far in this run with the same structure as the base,
    best first. Lets the variation model avoid settings that were measured."""
    sig = structure_signature(base.formula)
    seen, rows = {formula_key(base.formula)}, []
    for c in sorted((c for c in tried if c.formula and c.score is not None),
                    key=lambda c: -c.score):
        key = formula_key(c.formula)
        if key in seen or structure_signature(c.formula) != sig:
            continue
        seen.add(key)
        rows.append(f"{c.formula}  ->  {c.score:.4f}")
    return "\n".join(rows[:limit]) or "None yet."


def generate_neighbours(base: Candidate, stats: dict | None, history: str, api,
                        prompt: str, task: str, template: str, generation: int,
                        first_id: int, n_variants: int, n_counter: int) -> list[Candidate]:
    """Neighbours of the measured base formula, one model call for all of them.

    Each neighbour is a variant of kind "refine" or "counter" with the base as
    parent and the model's rationale. They are checked by the parser only:
    they deviate from the idea on purpose, so the fidelity check does not apply.
    An invalid neighbour is kept with formula None, like an invalid hybrid.
    """
    response = api.generate(prompt.format(
        n_variants=n_variants, n_counter=n_counter, idea=base.idea,
        formula=base.formula, history=history, **format_result(base, stats)))
    blocks = extract_variants(response)
    if not blocks:
        print("  variation produced no parseable variant")
        return []

    out = []
    for offset, (kind, rationale, formula) in enumerate(blocks[:n_variants]):
        error = validate_heuristic(formula, task, template)
        if error is not None:
            print(f"  invalid variant: {formula}\n{error}")
        attempt = {"formula": formula, "error": error}
        if offset == 0:
            attempt["response"] = response      # one response holds all variants
        out.append(Candidate(
            id=first_id + offset, generation=generation, origin="variant",
            parents=[base.id], idea=base.idea,
            formula=None if error else formula, attempts=[attempt],
            score=None, wrong_answers=None, errors=None,
            kind=kind or "refine", rationale=rationale or None))
    return out


def generate_hybrids(pool: list[Candidate], api, prompt: str, task: str,
                     template: str, generation: int, first_id: int,
                     n_hybrids: int) -> list[Candidate]:
    """Recombinations of the pool, one model call for all of them.

    An invalid hybrid is kept with formula None rather than retried: a crossover
    that does not parse is cheap to replace next round and not worth a second
    call.
    """
    response = api.generate(prompt.format(n_hybrids=n_hybrids,
                                          population=format_population(pool)))
    hybrids = extract_hybrids(response)
    if not hybrids:
        print("  crossover produced no parseable hybrid")
        return []

    known = {c.id for c in pool}
    candidates = []
    for offset, (parents, rationale, formula) in enumerate(hybrids):
        parents = [p for p in parents if p in known]
        error = validate_heuristic(formula, task, template)
        if error is not None:
            print(f"  invalid hybrid: {formula}\n{error}")
        candidates.append(Candidate(
            id=first_id + offset, generation=generation, origin="crossover",
            parents=parents,
            idea=rationale or f"Crossover of candidates {parents}.",
            formula=None if error else formula,
            attempts=[{"formula": formula, "error": error}],
            score=None, wrong_answers=None, errors=None,
            rationale=rationale or None))
    return candidates


def measure(candidate: Candidate, queries, baseline, task, template, timeout,
            run_dir: Path, measured: dict[str, Candidate],
            log: ProgressLog, stats: dict[int, dict],
            results: dict[int, dict]) -> None:
    """Fill in score, wrong_answers and errors. Candidates without a formula stay
    unmeasured, and an unmeasured candidate can never be selected.

    `measured` maps formula_key to the first candidate measured with that
    formula in this run. A formula that is already in it is not measured again:
    its results are copied and duplicate_of names the original. If the original
    is a known result of the seed, known_from names its source instead.

    The result of every query is appended to queries.jsonl right away, so the
    dashboard sees a measurement before the generation is written. `stats`
    receives wins, losses and timeouts per candidate for the variation prompt,
    `results` the backtracks per query, to compare a counter with its base.
    """
    if candidate.formula is None or candidate.score is not None:
        return

    key = formula_key(candidate.formula)
    original = measured.get(key)
    if original is not None:
        candidate.score = original.score
        candidate.wrong_answers = original.wrong_answers
        candidate.errors = original.errors
        if original.origin == "known":
            # measured in an earlier run with the same benchmark and settings
            candidate.duplicate_of = None
            candidate.known_from = original.known_from
            print(f"  [{candidate.id}] {candidate.kind or candidate.origin}: known from "
                  f"{original.known_from}, not measured")
            log.event("candidate_known", candidate_id=candidate.id, known_from=original.known_from,
                      score=original.score, errors=original.errors,
                      wrong_answers=original.wrong_answers)
            return
        candidate.duplicate_of = original.id
        if original.id in stats:
            stats[candidate.id] = stats[original.id]
        if original.id in results:
            results[candidate.id] = results[original.id]
        print(f"  [{candidate.id}] {candidate.kind or candidate.origin}: duplicate of "
              f"{original.id}, not measured")
        log.event("candidate_duplicate", candidate_id=candidate.id,
                  duplicate_of=original.id)
        return

    log.event("measure_started", candidate_id=candidate.id, origin=candidate.origin)
    start = time.perf_counter()
    score, wrong_answers, errors, per_query = calculate_candidate_score(
        queries, baseline, candidate.formula, task, template, timeout)
    with (run_dir / "queries.jsonl").open("a") as fh:
        for record in per_query:
            fh.write(json.dumps({"candidate_id": candidate.id, **record}) + "\n")
    candidate.score = score
    candidate.wrong_answers = wrong_answers
    candidate.errors = errors
    measured[key] = candidate
    results[candidate.id] = {r["query"]: (r["backtracks"], r["timed_out"]) for r in per_query}
    failed = [r["timed_out"] or r["error"] is not None for r in per_query]
    stats[candidate.id] = {
        "n": len(per_query),
        "wins": sum(1 for r, f in zip(per_query, failed) if not f and r["ratio"] > 1),
        # a wrong answer has the penalty ratio, below 1; it is counted separately
        "losses": sum(1 for r, f in zip(per_query, failed) if not f and r["ratio"] < 1) - wrong_answers,
        "timeouts": sum(failed),
    }
    log.event("candidate_measured", candidate_id=candidate.id,
              seconds=round(time.perf_counter() - start, 3), score=score,
              wrong_answers=wrong_answers, errors=errors)
    print(f"  [{candidate.id}] {candidate.kind or candidate.origin} {score:.4f} "
          f"({wrong_answers} wrong, {errors} failed)  {candidate.formula}")


def changed_queries(a: int, b: int, results: dict[int, dict]) -> tuple[int, int] | None:
    """On how many queries candidates a and b differ in backtracks or timeouts,
    out of the queries both were measured on. None without per-query results."""
    ra, rb = results.get(a), results.get(b)
    if not ra or not rb:
        return None
    common = ra.keys() & rb.keys()
    return sum(1 for q in common if ra[q] != rb[q]), len(common)


def counter_test(family: list[Candidate], results: dict[int, dict]) -> dict | None:
    """The outcome of the counter variant, decided here rather than by the
    analysis model: a counter that hardly changes the search tests nothing.

    verdict is "inconclusive" if the counter changed fewer than
    COUNTER_MIN_EFFECT of the queries, "not supported" if it scored at least as
    well as the base, "supported" if it scored worse. None without a measured
    base and counter.
    """
    base = family[0] if family and family[0].kind == "base" else None
    counters = [c for c in family if c.kind == "counter" and c.score is not None]
    if base is None or base.score is None or not counters:
        return None
    counter = counters[0]
    changed = changed_queries(base.id, counter.id, results)
    out = {"base": base.id, "counter": counter.id, "base_score": base.score,
           "counter_score": counter.score,
           "changed": None if changed is None else changed[0],
           "n_queries": None if changed is None else changed[1]}
    if changed is not None and changed[0] < COUNTER_MIN_EFFECT * changed[1]:
        out["verdict"] = "inconclusive"
        out["text"] = (f"Inconclusive. The counter variant changed the backtracks on only "
                       f"{changed[0]} of {changed[1]} queries, so the inverted component has "
                       f"little influence on the order at this weight. This says nothing about "
                       f"whether the idea is right; the component needs more weight to be tested.")
    elif counter.score >= base.score:
        out["verdict"] = "not supported"
        out["text"] = (f"Not supported. The counter variant ({counter.score:.4f}) scored at least as "
                       f"well as the base ({base.score:.4f}) while changing the search on "
                       f"{out['changed']} of {out['n_queries']} queries.")
    else:
        out["verdict"] = "supported"
        out["text"] = (f"Supported. The counter variant ({counter.score:.4f}) scored worse than the "
                       f"base ({base.score:.4f}) while changing the search on "
                       f"{out['changed']} of {out['n_queries']} queries.")
    return out


def format_family(family: list[Candidate], results: dict[int, dict] | None = None) -> str:
    """The base formula and its neighbours for the analysis prompt, so it can
    see whether the counter variant beat the base."""
    rows = []
    for c in family:
        score = "not measured" if c.score is None else f"{c.score:.4f}"
        line = f"{c.kind}: {c.formula or '(no valid formula)'}  ->  {score}"
        if results is not None and c.kind != "base" and c.score is not None:
            changed = changed_queries(family[0].id, c.id, results)
            if changed is not None:
                line += f"  (search differs from the base on {changed[0]} of {changed[1]} queries)"
        if c.rationale:
            line += f"\n  rationale: {c.rationale}"
        rows.append(line)
    return "\n".join(rows) or "No variant was measured."


def analyse(api, prompt_template: str, candidate: Candidate, best: Candidate,
            family: list[Candidate], generation_best: Candidate,
            results: dict[int, dict], counter: dict | None) -> str:
    """What this candidate did differently from the best one so far, and what
    the variants of the idea, the counter variant in particular, say about it.

    The text is the only thing the next idea sees of this generation, so it is
    written for a model, not for a reader.
    """
    origin = generation_best.kind or generation_best.origin
    prompt = prompt_template.format(
        variants=format_family(family, results),
        counter_test=counter["text"] if counter else "No counter variant was measured.",
        generation_best_origin=origin,
        generation_best_formula=generation_best.formula,
        generation_best_score=generation_best.score,
        generation_best_rationale=generation_best.rationale or generation_best.idea,
        best_idea=best.idea, best_formula=best.formula, best_score=best.score,
        idea=candidate.idea, formula=candidate.formula, score=candidate.score,
        wrong_answers=candidate.wrong_answers, errors=candidate.errors,
        attempts=len(candidate.attempts),
    )
    return api.generate(prompt)


def write_generation(run_dir: Path, generation: int, idea: str,
                     population: list[Candidate], analysis: str | None,
                     crossover_rounds: list[dict] | None = None,
                     counter: dict | None = None) -> None:
    """One file per generation with everything that was tried, plus one summary
    line per candidate so a run can be scanned without opening every file.

    crossover_rounds records pool, innovation ratings, fitness and pruning per
    round, so the selection can be traced afterwards.
    """
    path = run_dir / f"generation_{generation:03d}.json"
    path.write_text(json.dumps({
        "generation": generation,
        "idea": idea,
        "analysis": analysis,
        "candidates": [asdict(c) for c in population],
        "crossover_rounds": crossover_rounds or [],
        "counter_test": counter,
    }, indent=2))
    with (run_dir / "summary.jsonl").open("a") as fh:
        for c in population:
            fh.write(json.dumps(summary_line(c)) + "\n")


SEED_DEFAULTS = {"name": None, "description": "", "created_from": [], "distilled_by": None,
                 "valid_for": None, "heuristic": None, "population": [], "tips": {},
                 "first_analysis": None, "known": []}
TIP_SECTIONS = (("worked", "What worked"), ("did_not_work", "What did not work"),
                ("untested_combinations", "Combinations not yet tried"),
                ("directions", "Promising directions"))


def load_seed(path: Path) -> dict:
    """A seed file with every field present. heuristic is required: it is
    generation 0 of the run. A Markdown fence around the JSON is removed."""
    text = Path(path).read_text().strip()
    # a seed copied from a chat often keeps its Markdown fence
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    try:
        seed = {**SEED_DEFAULTS, **json.loads(text)}
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Seed {path} is not valid JSON: {e.msg} at line {e.lineno}, "
                           f"column {e.colno}") from None
    h = seed["heuristic"]
    if not h or not h.get("formula"):
        raise RuntimeError(f"Seed {path} has no heuristic formula")
    seed["name"] = seed["name"] or Path(path).stem
    return seed


def seed_mismatch(seed: dict, benchmark: Path, task: str, solver_cmd: str,
                  timeout: int) -> list[str]:
    """The settings in which the run differs from the seed's valid_for. The
    known results only hold under the same benchmark, task, solver command and
    timeout; an empty list means they can be reused. A seed without valid_for
    has no known results to check."""
    v = seed.get("valid_for")
    if not v:
        return []
    run = {"benchmark": str(benchmark), "task": task, "solver_cmd": solver_cmd,
           "timeout_s": timeout}
    return [k for k in run if k in v and str(v[k]) != str(run[k])]


def render_tips(tips: dict | str | None) -> str:
    """The seed's tips as the GUIDANCE section of the idea prompt."""
    if not tips:
        return "None."
    if isinstance(tips, str):
        return tips.strip() or "None."
    parts = []
    for key, title in TIP_SECTIONS:
        items = tips.get(key) or []
        if items:
            parts.append(title + ":\n" + "\n".join(f"- {i}" for i in items))
    return "\n\n".join(parts) or "None."


def seed_basis(entry: dict) -> str | None:
    """Where a seed formula comes from, as the candidate's rationale:
    measured, simplified or new, with the source ids if given."""
    basis = entry.get("basis")
    if not basis:
        return None
    sources = entry.get("sources") or []
    return f"seed, {basis}" + (f" from {', '.join(map(str, sources))}" if sources else "")


def best_known_dropped(seed: dict) -> str | None:
    """The best known formula if the seed's heuristic and population leave it
    out, else None. The next run should not start behind the last one."""
    known = [k for k in seed.get("known") or []
             if k.get("formula") and k.get("score") is not None]
    if not known:
        return None
    best = max(known, key=lambda k: k["score"])
    starts = {formula_key(e["formula"]) for e in [seed["heuristic"]] + list(seed["population"])}
    return None if formula_key(best["formula"]) in starts else best["formula"]


def known_candidates(seed: dict) -> list[Candidate]:
    """The seed's known formulas as unmeasured stand-ins for the duplicate
    cache. They get negative ids so they never collide with this run's ids,
    and they are never written to the log or put into the pool."""
    out = []
    for i, k in enumerate(seed.get("known") or []):
        if not k.get("formula") or k.get("score") is None:
            continue
        out.append(Candidate(id=-(i + 1), generation=-1, origin="known", parents=[],
                             idea="", formula=k["formula"], attempts=[], score=k["score"],
                             wrong_answers=k.get("wrong_answers", 0), errors=k.get("errors", 0),
                             known_from=k.get("source") or f"seed/{i}"))
    return out


def check_templates(templates: dict[str, tuple[str, set[str]]]) -> None:
    """Fail at once if a prompt has a placeholder the code does not fill.
    Without this, a prompt newer than the code fails at the first call that
    uses it, which can be hours into a run."""
    problems = []
    for name, (text, provided) in templates.items():
        needed = {f.split(".")[0].split("[")[0]
                  for _, f, _, _ in string.Formatter().parse(text) if f}
        missing = needed - provided
        if missing:
            problems.append(f"{name}: {sorted(missing)}")
    if problems:
        raise RuntimeError("Prompt placeholders the code does not fill (prompt and code "
                           "versions differ?): " + "; ".join(problems))


def main():
    global _active_log
    task = "DC-PR"
    timeout = 30
    rng = random.Random(SEED)

    language = read_file(str(PROMPTS / "language.txt"))
    idea_prompt = read_file(str(PROMPTS / "idea_prompt.txt"))
    analysis_prompt = read_file(str(PROMPTS / "analysis_prompt.txt"))
    formula_prompt = language + "\n\n" + read_file(str(PROMPTS / "formula_min.txt"))
    repeat_prompt = language + "\n\n" + read_file(str(PROMPTS / "formula_repeat.txt"))
    crossover_prompt = language + "\n\n" + read_file(str(PROMPTS / "crossover.txt"))
    innovation_prompt = language + "\n\n" + read_file(str(PROMPTS / "innovation.txt"))
    variation_prompt = language + "\n\n" + read_file(str(PROMPTS / "variation.txt"))
    # the language sits in the middle of this prompt, so it is spliced in rather
    # than prepended; .format later sees it exactly as in the other prompts
    fidelity_prompt = read_file(str(PROMPTS / "fidelity.txt")).replace("{language}", language)
    if not all([language, idea_prompt, analysis_prompt, fidelity_prompt]):
        raise RuntimeError("Could not read one of the prompt templates")
    check_templates({
        "idea_prompt": (idea_prompt, {"analysis", "tried", "tips"}),
        "formula_min": (formula_prompt, {"idea"}),
        "formula_repeat": (repeat_prompt, {"idea", "formula", "errors_in_heuristic"}),
        "variation": (variation_prompt, {"n_variants", "n_counter", "idea", "formula", "history",
                                         "score", "wrong_answers", "wins", "losses",
                                         "timeouts", "n_queries"}),
        "crossover": (crossover_prompt, {"n_hybrids", "population"}),
        "innovation": (innovation_prompt, {"population"}),
        "fidelity": (fidelity_prompt, {"idea", "formula"}),
        "analysis_prompt": (analysis_prompt, {
            "best_idea", "best_formula", "best_score", "idea", "formula", "score",
            "wrong_answers", "errors", "attempts", "variants", "counter_test",
            "generation_best_origin", "generation_best_formula", "generation_best_score",
            "generation_best_rationale"}),
    })

    seed_path = Path(sys.argv[1]) if len(sys.argv) > 1 else SEED_FILE
    if not seed_path.is_absolute() and not seed_path.exists():
        # "seeds/x.json" works from any working directory, e.g. a PyCharm run
        seed_path = Path(__file__).resolve().parent / seed_path
    seed = load_seed(seed_path)
    mismatch = seed_mismatch(seed, BENCHMARK, task, SOLVER_CMD, timeout)
    tips = render_tips(seed["tips"])

    # one client per available model
    oss_api = GPTCallAPI(Config.OPENAI_API_BASE, Config.OPENAI_API_KEY, Config.OPENAI_MODEL)
    mistral_api = GPTCallAPI(Config.CLAUDE_API_BASE, Config.CLAUDE_API_KEY, Config.CLAUDE_MODEL)
    qwen_api = GPTCallAPI(Config.DEEPSEEK_API_BASE, Config.DEEPSEEK_API_KEY, Config.DEEPSEEK_MODEL)

    # which model does which task; change only these lines to swap models
    idea_api = qwen_api
    formula_api = mistral_api
    variation_api = qwen_api
    fidelity_api = qwen_api
    crossover_api = mistral_api
    innovation_api = mistral_api
    analysis_api = qwen_api

    run_dir = RESULTS / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps({
        "started": EXECUTION_START_TIME,
        "benchmark": str(BENCHMARK),
        "task": task,
        "solver_cmd": SOLVER_CMD,
        "timeout_s": timeout,
        "generations": GENERATIONS,
        "n_variants": N_VARIANTS,
        "n_counter": N_COUNTER,
        "counter_min_effect": COUNTER_MIN_EFFECT,
        "n_references": N_REFERENCES,
        "population_size": POPULATION_SIZE,
        "crossover_rounds": CROSSOVER_ROUNDS,
        "max_tries": MAX_TRIES,
        "seed": SEED,
        "seed_name": seed["name"],
        "seed_file": str(seed_path),
        "seed_created_from": seed["created_from"],
        "seed_known": 0 if mismatch else len(seed["known"]),
        # read from the clients, so the log always shows what was called
        "idea_model": idea_api.config.model_name,
        "formula_model": formula_api.config.model_name,
        "variation_model": variation_api.config.model_name,
        "fidelity_model": fidelity_api.config.model_name,
        "crossover_model": crossover_api.config.model_name,
        "innovation_model": innovation_api.config.model_name,
        "analysis_model": analysis_api.config.model_name,
    }, indent=2))

    # the prompts steer every candidate, so a run is only reproducible with the
    # versions that produced it
    for name in ("language", "idea_prompt", "formula_min", "formula_repeat",
                 "variation", "crossover", "innovation", "analysis_prompt", "fidelity"):
        (run_dir / f"{name}.txt").write_text(read_file(str(PROMPTS / f"{name}.txt")))
    # the seed steers the run as much as the prompts
    (run_dir / "seed.json").write_text(json.dumps(seed, indent=2))

    log = ProgressLog(run_dir)
    _active_log = log
    log.event("run_started")

    # wrapped after config.json is written, which reads the plain clients
    idea_api = TimedAPI(idea_api, "idea", log)
    formula_api = TimedAPI(formula_api, "formula", log)
    variation_api = TimedAPI(variation_api, "variation", log)
    fidelity_api = TimedAPI(fidelity_api, "fidelity", log)
    crossover_api = TimedAPI(crossover_api, "crossover", log)
    innovation_api = TimedAPI(innovation_api, "innovation", log)
    analysis_api = TimedAPI(analysis_api, "analysis", log)

    queries = load_queries(BENCHMARK)
    start = time.perf_counter()
    baseline = load_baseline(BENCHMARK, task, SOLVER_CMD, timeout)
    log.event("baseline_loaded", seconds=round(time.perf_counter() - start, 3),
              n_queries=len(queries), n_baseline=len(baseline))

    # the shared baseline.json is re-measured when the template changes, so each
    # run keeps the values it was scored against; n_queries shows how many
    # queries were skipped for lack of a baseline value
    (run_dir / "baseline.json").write_text(json.dumps({
        "task": task,
        "template": SOLVER_CMD,
        "n_queries": len(queries),
        "baseline_values": baseline,
    }, indent=2))

    # every formula measured in this run, so a duplicate is not measured twice
    measured_by_formula: dict[str, Candidate] = {}
    query_stats: dict[int, dict] = {}      # per candidate: wins, losses, timeouts
    query_results: dict[int, dict] = {}    # per candidate: backtracks per query

    # a seed may propose new formulas; check them all with the parser before
    # anything is measured, so an invalid seed stops the run at once
    invalid = []
    for entry in [seed["heuristic"]] + list(seed["population"]):
        error = validate_heuristic(entry["formula"], task, SOLVER_CMD)
        if error is not None:
            invalid.append(f"{entry['formula']}: {error}")
    if invalid:
        raise RuntimeError(f"Seed {seed['name']} has formulas the solver rejects:\n"
                           + "\n".join(invalid))
    dropped = best_known_dropped(seed)
    if dropped:
        print(f"seed {seed['name']}: the best known formula is not in heuristic or "
              f"population: {dropped}")
        log.event("seed_best_dropped", formula=dropped)

    # generation 0: the seed's heuristic and population. The default heuristic is
    # the reference of every score, so it scores 1.0 by definition and is not
    # measured; any other seed formula is measured again in this run, so every
    # score here comes from the same benchmark and baseline
    default = Candidate(id=0, generation=0, origin="default", parents=[],
                        idea=DEFAULT_IDEA, formula=DEFAULT_HEURISTIC, attempts=[],
                        score=1.0, wrong_answers=0, errors=0)
    measured_by_formula[formula_key(default.formula)] = default
    log.generation = 0
    generation0, next_id = [], 1
    for entry in [seed["heuristic"]] + list(seed["population"]):
        if formula_key(entry["formula"]) == formula_key(DEFAULT_HEURISTIC):
            c = default
            if entry.get("idea"):
                c.idea = entry["idea"]
        else:
            c = Candidate(id=next_id, generation=0, origin="seed", parents=[],
                          idea=entry.get("idea") or "", formula=entry["formula"],
                          attempts=[], score=None, wrong_answers=None, errors=None,
                          rationale=seed_basis(entry))
            next_id += 1
            measure(c, queries, baseline, task, SOLVER_CMD, timeout, run_dir,
                    measured_by_formula, log, query_stats, query_results)
        if c not in generation0:
            generation0.append(c)
    if default not in generation0:
        # the reference stays in the population as a parent even if the seed
        # does not name it
        generation0.insert(0, default)
    first_analysis = seed["first_analysis"] or FIRST_ANALYSIS
    write_generation(run_dir, 0, seed["heuristic"].get("idea") or DEFAULT_IDEA,
                     generation0, first_analysis)

    # known results from earlier runs: only into the cache, after generation 0,
    # so the seed formulas themselves are measured again
    if mismatch:
        print(f"seed {seed['name']}: known results ignored, run differs in {mismatch}")
        log.event("seed_known_ignored", differs_in=mismatch)
    else:
        loaded = 0
        for k in known_candidates(seed):
            key = formula_key(k.formula)
            if key not in measured_by_formula:
                measured_by_formula[key] = k
                loaded += 1
        log.event("seed_loaded", seed=seed["name"], known=loaded)

    measured0 = [c for c in generation0 if c.score is not None]
    best = max(measured0, key=lambda c: c.score)
    tried = list(generation0)
    # crossover pool, carried between generations; starts with the seed
    population = add_to_pool([], sorted(measured0, key=lambda c: -c.score))[:POPULATION_SIZE]
    analysis = first_analysis

    for generation in range(1, GENERATIONS + 1):
        print(f"\n=== generation {generation}/{GENERATIONS} ===")
        log.generation = generation
        log.event("generation_started")
        generation_start = time.perf_counter()

        idea = idea_api.generate(idea_prompt.format(analysis=analysis, tips=tips,
                                                    tried=format_tried(tried)))
        print(f"IDEA: {idea}")
        log.event("idea", idea=idea.strip())

        # the idea as one formula, checked for fidelity once
        base = translate_idea(idea, formula_api, formula_prompt, repeat_prompt,
                              fidelity_api, fidelity_prompt, task, SOLVER_CMD,
                              generation, next_id, format_references(tried, best))
        next_id += 1
        print(base_status(base))
        log.event("base_translated", candidate_id=base.id, ok=base.formula is not None)
        measure(base, queries, baseline, task, SOLVER_CMD, timeout, run_dir,
                measured_by_formula, log, query_stats, query_results)
        family = [base]

        # neighbours of the base: refine its settings, and counter-test the idea
        if base.score is not None:
            variants = generate_neighbours(
                base, query_stats.get(base.id), format_history(base, tried + [base]),
                variation_api, variation_prompt, task, SOLVER_CMD, generation, next_id,
                N_VARIANTS, N_COUNTER)
            next_id += len(variants)
            valid = [c for c in variants if c.formula is not None]
            kinds = [c.kind for c in valid]
            print(f"{len(valid)}/{len(variants)} neighbours valid ({kinds.count('refine')} refine, "
                  f"{kinds.count('counter')} counter), measuring")
            log.event("variants_generated", n_variants=len(variants), n_valid=len(valid))
            for candidate in valid:
                measure(candidate, queries, baseline, task, SOLVER_CMD, timeout, run_dir,
                        measured_by_formula, log, query_stats, query_results)
            family += variants

        # everything this generation touched, for the record
        all_candidates = list(family)

        # only the best of the base and its variants joins the population, which
        # carries over from the last generation and always holds the best so far
        measured_family = [c for c in family if c.score is not None]
        family_best = max(measured_family, key=lambda c: c.score) if measured_family else None
        pool = add_to_pool(population, [family_best] if family_best else [])

        crossover_rounds = []       # selection record for the generation file
        for rounds in range(1, CROSSOVER_ROUNDS + 1):
            if len(pool) < 2:
                break
            n_hybrids = max(1, len(pool) // 2)
            print(f"crossover round {rounds}: pool {len(pool)}, {n_hybrids} hybrid(s)")

            pool_before = [c.id for c in pool]
            hybrids = generate_hybrids(pool, crossover_api, crossover_prompt, task,
                                       SOLVER_CMD, generation, next_id, n_hybrids)
            next_id += len(hybrids)
            all_candidates.extend(hybrids)

            for candidate in hybrids:
                measure(candidate, queries, baseline, task, SOLVER_CMD, timeout, run_dir,
                        measured_by_formula, log, query_stats, query_results)
            # a hybrid that repeats a pool member's formula adds nothing to select from
            pool = add_to_pool(pool, hybrids)

            innovation = parse_innovation(innovation_api.generate(
                innovation_prompt.format(
                    population=format_population(pool, with_idea=False))))
            fit = {c.id: fitness(c.score,
                                 innovation.get(c.id, DEFAULT_INNOVATION), rng)
                   for c in pool}

            before = len(pool)
            pool = prune(pool, fit, POPULATION_SIZE)
            print(f"  pruned {before} -> {len(pool)}")

            # ids missing from innovation got DEFAULT_INNOVATION
            crossover_rounds.append({
                "round": rounds,
                "pool_before": pool_before,
                "hybrids": [c.id for c in hybrids],
                "innovation": innovation,
                "fitness": fit,
                "pool_after": [c.id for c in pool],
            })
            log.event("crossover_round", round=rounds, pool_before=pool_before,
                      hybrids=[c.id for c in hybrids],
                      pool_after=[c.id for c in pool])
        population = pool

        tried.extend(all_candidates)

        measured = [c for c in all_candidates if c.score is not None]
        if not measured:
            # nothing to compare and nothing to learn from; keep the previous
            # analysis so the next idea is not left without context
            print("no measured candidate this generation")
            write_generation(run_dir, generation, idea, all_candidates, None,
                             crossover_rounds)
            log.event("generation_finished",
                      seconds=round(time.perf_counter() - generation_start, 3),
                      n_candidates=len(all_candidates), best_score=None)
            continue

        generation_best = max(measured, key=lambda c: c.score)
        # the analysis is about the idea: its best variant, or the best hybrid
        # if the idea produced no measurable formula
        counter = counter_test(family, query_results)
        if counter:
            print(f"counter test: {counter['verdict']}")
        analysis = analyse(analysis_api, analysis_prompt, family_best or generation_best,
                           best, family, generation_best, query_results, counter)
        print(f"ANALYSIS: {analysis}")

        write_generation(run_dir, generation, idea, all_candidates, analysis,
                         crossover_rounds, counter)

        if generation_best.score > best.score:
            best = generation_best
            print(f"new best: {best.score:.4f}")

        log.event("generation_finished",
                  seconds=round(time.perf_counter() - generation_start, 3),
                  n_candidates=len(all_candidates),
                  best_score=generation_best.score, run_best_id=best.id)

    print(f"\nbest: generation {best.generation}, id {best.id}, score {best.score}")
    print(best.formula)
    print(f"records in {run_dir}")
    log.generation = GENERATIONS
    log.event("run_finished", best_id=best.id, best_score=best.score)


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        # a crash or Ctrl+C still reaches the log, so the dashboard can tell an
        # aborted run from one that is still going
        if _active_log is not None:
            _active_log.event("run_failed", error=repr(e))
        raise