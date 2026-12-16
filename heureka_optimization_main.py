from pathlib import Path
from dataclasses import asdict, dataclass, field

import argparse
import json
import re
import random
import shutil
import statistics
import string
import time
from datetime import datetime

from claude_code_api import ClaudeCodeAPI
from benchmark import load_queries, load_baseline, measure_candidate, MAX_FAILURES, WORKERS, Query
from config import Config
from file_utils import read_file
from gp_tree import FormulaError, parse_sexpr, show, show_in_text, to_prefix
from llm_api import GPTCallAPI
from loop_config import LoopConfig, PRESETS, get_preset
from measure_solver import run_once
from population import (Candidate, summary_line, format_tried, fitness, prune,
                        formula_key, structure_signature, add_to_pool,
                        DEFAULT_INNOVATION)

EXECUTION_START_TIME = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
MINI_AF = Path(__file__).resolve().parent / "test_instance.af"
#BENCHMARK = Path("/work/data/G2IO_heureka_dcpr/benchmark_PR_DC_20261016_120429_1_arg_per_graph")
BENCHMARK = Path("/work/data/WS_k4_heureka_dcpr/DC-PR_hard_balanced_i23_5-15")

RESULTS = Path(__file__).resolve().parent / "work" / "results"
# next to this script, so the loop works from any working directory (PyCharm,
# docker exec, another folder)
PROMPTS = Path(__file__).resolve().parent / "prompt_af"
SEEDS = Path(__file__).resolve().parent / "seeds"
# the starting point of a run: generation 0, tips for the idea model and the
# formulas known from earlier runs; a path given on the command line wins
SEED_FILE = SEEDS / "default.json"
SOLVER_CMD = "heureka -p {task} -f {file} -H {heuristic} -a {arg} -d 1"

# the loop structure (ideas, refinement, selection, stop, distillation) is a
# preset in loop_config.py; this one runs when no --preset is given, e.g. from PyCharm
DEFAULT_PRESET = "current"

COUNTER_MIN_EFFECT = 0.1    # share of queries a counter must change to count as a test
N_REFERENCES = 5            # measured formulas shown to the formula and fidelity models
MAX_TRIES = 5              # per idea; a formula that fails twice is suspect anyway
SEED = 42                  # the fitness has a random term; without this no run repeats
DISTILL_TOP = 40            # best distinct formulas shown to the distillation model
DISTILL_BOTTOM = 10         # and the worst, so it also sees what failed
DISTILL_TRIES = 2           # a distillation whose JSON does not parse is asked once more
FORMAT_RETRIES = 1          # a response without EXPRESSION: is asked again this often
HYBRID_RETRIES = 1          # an invalid hybrid is repaired this often with the parser error
# the lessons file carries what earlier runs on the same benchmark learned; it is
# shown to the idea, variation and crossover models and extended by this model
# at the end of every run
LESSONS_MODEL = "claude-opus"
LESSON_HEADINGS = ("BEST FORMULAS SO FAR:", "WHAT WORKED:", "WHAT DID NOT WORK:",
                   "FAMILIES ALREADY EXPLORED", "OPEN QUESTIONS")
FORMAT_REMINDER = ("\n\nYOUR LAST ANSWER CONTAINED NO LINE STARTING WITH 'EXPRESSION:'. "
                   "Answer again and end with exactly one line of the form\n"
                   "EXPRESSION: <the expression>")

# the endpoints a role in LoopConfig.models can name. HTTP endpoints: the Config
# attributes (base URL, key, model) behind them; only the ones a preset uses
# have to exist in config.py. Claude endpoints: the model passed to the Claude
# Code CLI, which runs on the Claude subscription (CLAUDE_CODE_OAUTH_TOKEN).
# Full model IDs rather than aliases, so config.json names the exact model.
HTTP_ENDPOINTS = {
    "oss": ("OPENAI_API_BASE", "OPENAI_API_KEY", "OPENAI_MODEL"),
    "mistral": ("CLAUDE_API_BASE", "CLAUDE_API_KEY", "CLAUDE_MODEL"),
    "qwen": ("DEEPSEEK_API_BASE", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL"),
}
CLAUDE_CODE_ENDPOINTS = {
    "claude-haiku": "claude-haiku-5-5",
    "claude-sonnet": "claude-sonnet-5-5",
    "claude-opus": "claude-opus-5-5",
}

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
        return _continue_open(same, lines, index)
    for j in range(index + 1, len(lines)):
        line = _clean(lines[j])
        if line.startswith("```"):
            continue
        line = line.strip("`").strip()
        if not line:
            continue
        if line.startswith(LABELS):
            return None, index
        return _continue_open(line, lines, j)
    return None, index


def _continue_open(value: str, lines: list[str], index: int) -> tuple[str, int]:
    """`value` with the following lines appended while it has more "(" than ")",
    for an S-expression the model spread over several lines. Stops at a label,
    a code fence or the end of the response; parse_sexpr then reports the
    parenthesis that was never closed."""
    j = index
    while value.count("(") > value.count(")") and j + 1 < len(lines):
        line = _clean(lines[j + 1])
        if line.startswith("```") or line.startswith(LABELS):
            break
        j += 1
        line = line.strip("`").strip()
        if line:
            value = f"{value} {line}"
    return value, j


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
        block = f"id {c.id} | score {c.score:.4f} | {show(c.formula)}"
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


def check_formula(text: str, task: str, template: str) -> tuple[str | None, str | None]:
    """A formula the LLM wrote as an S-expression, in prefix notation for the
    solver: (prefix, None), or (None, error) if it does not parse. The parser
    error names the group it is in, so it goes back to the model as it is. The
    solver checks the prefix form as well, for anything the parser lets pass."""
    try:
        prefix = to_prefix(parse_sexpr(text))
    except FormulaError as e:
        return None, str(e)
    error = validate_heuristic(prefix, task, template)
    if error is not None:
        return None, error
    return prefix, None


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
        rows.append(f"{label} (score {c.score:.4f}): {show(c.formula)}")
        if len(rows) >= n:
            break
    return ("REFERENCE FORMULAS (measured earlier in this run; when the idea refers to "
            "one of them, e.g. 'the best' or 'its backbone', this is the exact formula):\n"
            + "\n".join(rows))


def format_previous_attempts(attempts: list[dict], current: str | None) -> str:
    """The formulas tried before `current` and why each was rejected, for the
    repair prompt, so a repair does not return a formula that already failed."""
    rows = []
    for a in attempts:
        formula = a.get("formula")
        if not formula or formula == current:
            continue
        why = a.get("error") or a.get("fidelity_reason")
        if not why:
            continue
        rows.append(f"- {formula}\n  rejected: {why.splitlines()[0]}")
    return "\n".join(rows) or "None."


def ask_for_formulas(api, request: str, attempts: list[dict], what: str) -> list[str]:
    """The formulas of a response to `request`. A response without an
    EXPRESSION: line is asked again FORMAT_RETRIES times with a reminder of the
    format, since a lost formula costs a whole idea. A deliberate CANNOT
    TRANSLATE is accepted as it is. Every response without a formula is recorded
    in `attempts`."""
    for retry in range(FORMAT_RETRIES + 1):
        response = api.generate(request if retry == 0 else request + FORMAT_REMINDER)
        formulas = extract_expressions(response)
        if formulas:
            return formulas
        refused = extract_cannot_translate(response) is not None
        attempts.append({"formula": None,
                         "error": missing_expression_error(
                             response, f"no EXPRESSION: in {what}"),
                         "response": response, "format_retry": retry})
        if refused:
            break
        print(f"  no EXPRESSION: in {what}" + ("; asking again" if retry < FORMAT_RETRIES else ""))
    return []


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
    attempts = []
    formulas = ask_for_formulas(api, first_prompt.format(idea=task_idea), attempts, "response")

    def candidate(formula, attempts):
        return Candidate(id=cid, generation=generation, origin="variant", parents=[],
                         idea=idea, formula=formula, attempts=attempts, score=None,
                         wrong_answers=None, errors=None, kind="base")

    if not formulas:
        return candidate(None, attempts)

    # current is the model's text, the S-expression; prefix is what the solver gets
    current, prefix = formulas[0], None
    for attempt_no in range(max_tries):
        prefix, error = check_formula(current, task, template)
        attempt = {"formula": current, "prefix": prefix, "error": error}
        attempts.append(attempt)

        if error is None:
            verdict, reason, check_response = check_fidelity(
                fidelity_api, fidelity_prompt, task_idea, show(prefix))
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

        prefix = None                   # rejected, by the parser or the fidelity check
        if attempt_no == max_tries - 1:
            break                       # out of tries, last one still rejected
        fixed = ask_for_formulas(api, repeat_prompt.format(
            idea=task_idea, formula=current, errors_in_heuristic=feedback,
            previous_attempts=format_previous_attempts(attempts, current)),
            attempts, "retry response")
        if not fixed:
            break
        current = fixed[0]

    return candidate(prefix, attempts)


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
        rows.append(f"{show(c.formula)}  ->  {c.score:.4f}")
    return "\n".join(rows[:limit]) or "None yet."


def generate_neighbours(base: Candidate, stats: dict | None, history: str, api,
                        prompt: str, task: str, template: str, generation: int,
                        first_id: int, n_variants: int, n_counter: int,
                        tips: str = "None.") -> list[Candidate]:
    """Neighbours of the measured base formula, one model call for all of them.
    The variants follow the current tips (AESAT, Algorithm 2, line 3).

    Each neighbour is a variant of kind "refine" or "counter" with the base as
    parent and the model's rationale. They are checked by the parser only:
    they deviate from the idea on purpose, so the fidelity check does not apply.
    An invalid neighbour is kept with formula None, like an invalid hybrid.
    """
    response = api.generate(prompt.format(
        n_variants=n_variants, n_counter=n_counter, idea=base.idea,
        formula=show(base.formula), history=history, tips=tips, **format_result(base, stats)))
    blocks = extract_variants(response)
    if not blocks:
        print("  variation produced no parseable variant")
        return []

    out = []
    for offset, (kind, rationale, formula) in enumerate(blocks[:n_variants]):
        prefix, error = check_formula(formula, task, template)
        if error is not None:
            print(f"  invalid variant: {formula}\n{error}")
        attempt = {"formula": formula, "prefix": prefix, "error": error}
        if offset == 0:
            attempt["response"] = response      # one response holds all variants
        out.append(Candidate(
            id=first_id + offset, generation=generation, origin="variant",
            parents=[base.id], idea=base.idea,
            formula=prefix, attempts=[attempt],
            score=None, wrong_answers=None, errors=None,
            kind=kind or "refine", rationale=rationale or None))
    return out


def repair_hybrid(formula: str, error: str, parents: list[int], rationale: str,
                  pool: list[Candidate], api, repeat_prompt: str, task: str,
                  template: str, attempts: list[dict]) -> str | None:
    """An invalid hybrid rebuilt from the parser error, HYBRID_RETRIES times at
    most, with the formula_repeat prompt the translation uses. The "idea" it
    rebuilds is the crossover rationale with the parents' formulas, so the
    model keeps the intended combination. Returns the first valid formula, or
    None. Every try is recorded in `attempts`."""
    by_id = {c.id: c for c in pool}
    sources = "\n".join(f"parent {p}: {show(by_id[p].formula)}" for p in parents if p in by_id)
    idea = (f"A hybrid of the parent formulas below. {rationale}".strip()
            + (f"\n\nPARENT FORMULAS:\n{sources}" if sources else ""))
    for _ in range(HYBRID_RETRIES):
        fixed = ask_for_formulas(api, repeat_prompt.format(
            idea=idea, formula=formula, errors_in_heuristic=error,
            previous_attempts=format_previous_attempts(attempts, formula)),
            attempts, "hybrid repair")
        if not fixed:
            return None
        formula = fixed[0]
        prefix, error = check_formula(formula, task, template)
        attempts.append({"formula": formula, "prefix": prefix, "error": error, "repair": True})
        if error is None:
            print(f"  hybrid repaired: {formula}")
            return prefix
        print(f"  repair still invalid: {formula}\n{error}")
    return None


def generate_hybrids(pool: list[Candidate], api, prompt: str, task: str,
                     template: str, generation: int, first_id: int,
                     n_hybrids: int, tips: str = "None.",
                     repeat_prompt: str | None = None) -> list[Candidate]:
    """Recombinations of the pool, one model call for all of them. The hybrids
    follow the current tips (AESAT, Algorithm 3, line 3).

    An invalid hybrid is repaired with the parser error (repair_hybrid) when
    repeat_prompt is given; one that stays invalid is kept with formula None.
    """
    response = api.generate(prompt.format(n_hybrids=n_hybrids, tips=tips,
                                          population=format_population(pool)))
    hybrids = extract_hybrids(response)
    if not hybrids:
        print("  crossover produced no parseable hybrid")
        return []

    known = {c.id for c in pool}
    candidates = []
    for offset, (parents, rationale, formula) in enumerate(hybrids):
        parents = [p for p in parents if p in known]
        prefix, error = check_formula(formula, task, template)
        attempts = [{"formula": formula, "prefix": prefix, "error": error}]
        if error is not None:
            print(f"  invalid hybrid: {formula}\n{error}")
            if repeat_prompt is not None:
                repaired = repair_hybrid(formula, error, parents, rationale, pool, api,
                                         repeat_prompt, task, template, attempts)
                if repaired is not None:
                    prefix, error = repaired, None
        candidates.append(Candidate(
            id=first_id + offset, generation=generation, origin="crossover",
            parents=parents,
            idea=rationale or f"Crossover of candidates {parents}.",
            formula=prefix,
            attempts=attempts,
            score=None, wrong_answers=None, errors=None,
            rationale=rationale or None))
    return candidates


def measure(candidate: Candidate, queries, baseline, task, template, timeout,
            run_dir: Path, measured: dict[str, Candidate],
            log: ProgressLog, stats: dict[int, dict],
            results: dict[int, dict], capped: dict[str, int]) -> None:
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

    The measurement stops after more than MAX_FAILURES timeouts or errors, as
    in GP (benchmark.measure_candidate); seed formulas and an idea's base
    formula are exempt. A stopped
    candidate keeps score None, so it is never selected, and `capped` keeps its
    formula so a repeat is not measured again.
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

    if key in capped:
        candidate.duplicate_of = capped[key]
        print(f"  [{candidate.id}] {candidate.kind or candidate.origin}: repeats stopped "
              f"candidate {capped[key]}, not measured")
        log.event("candidate_duplicate", candidate_id=candidate.id, duplicate_of=capped[key],
                  capped=True)
        return

    log.event("measure_started", candidate_id=candidate.id, origin=candidate.origin)
    start = time.perf_counter()
    m = measure_candidate(queries, baseline, candidate.formula, task, template, timeout,
                          # seeds and an idea's first formula are measured in full: refinement
                          # starts from the base, and a weak base often refines into a good formula
                          max_failures=None if candidate.origin == "seed" or candidate.kind == "base"
                          else MAX_FAILURES)
    if m.stopped is not None:
        candidate.wrong_answers, candidate.errors = m.wrong_answers, m.errors
        capped[key] = candidate.id
        # for the analysis, which otherwise reads a stopped candidate as untested
        if not candidate.attempts:
            candidate.attempts.append({"formula": candidate.formula, "error": None})
        candidate.attempts[-1]["capped_after"] = len(m.per_query)
        log.event("candidate_capped", candidate_id=candidate.id, reason=m.stopped,
                  seconds=round(time.perf_counter() - start, 3), n_measured=len(m.per_query),
                  n_queries=m.n_queries, errors=m.errors)
        print(f"  [{candidate.id}] {candidate.kind or candidate.origin}: capped ({m.stopped}) "
              f"after {len(m.per_query)} queries  {candidate.formula}")
        return
    score, wrong_answers, errors, per_query = m.score, m.wrong_answers, m.errors, m.per_query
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
    see whether the counter variant beat the base. A variant without a score is
    marked as stopped early, as a repeat of a stopped one, or as not measured,
    so the analysis model does not read a failed variant as untested."""
    rows = []
    for c in family:
        score = "not measured" if c.score is None else f"{c.score:.4f}"
        capped_after = c.attempts[-1].get("capped_after") if c.attempts else None
        if c.score is None and c.formula is None:
            score = "not measured (invalid formula)"
        elif c.score is None and capped_after is not None:
            score = (f"stopped early: {c.errors} timeouts or errors in the first "
                     f"{capped_after} queries (hardest first), more than the "
                     f"{MAX_FAILURES} allowed; no score")
        elif c.score is None and c.duplicate_of is not None:
            score = (f"not measured: repeats candidate {c.duplicate_of}, which was "
                     f"stopped early for too many timeouts")
        line = f"{c.kind}: {show(c.formula) or '(no valid formula)'}  ->  {score}"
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
        generation_best_formula=show(generation_best.formula),
        generation_best_score=generation_best.score,
        generation_best_rationale=generation_best.rationale or generation_best.idea,
        best_idea=best.idea, best_formula=show(best.formula), best_score=best.score,
        idea=candidate.idea, formula=show(candidate.formula), score=candidate.score,
        wrong_answers=candidate.wrong_answers, errors=candidate.errors,
        attempts=len(candidate.attempts),
    )
    return api.generate(prompt)


def write_generation(run_dir: Path, generation: int, ideas: list[str],
                     population: list[Candidate], analysis: str | None,
                     crossover_rounds: list[dict] | None = None,
                     counters: list[dict] | None = None,
                     pool: list[Candidate] | None = None) -> None:
    """One file per generation with everything that was tried, plus one summary
    line per candidate so a run can be scanned without opening every file.

    crossover_rounds records pool, innovation ratings, fitness and pruning per
    round, so the selection can be traced afterwards. "idea" and "counter_test"
    keep their old form (the ideas joined, the first counter test) for readers
    of older runs; "ideas" and "counter_tests" hold all of them.
    """
    counters = [c for c in (counters or []) if c]
    path = run_dir / f"generation_{generation:03d}.json"
    path.write_text(json.dumps({
        "generation": generation,
        "idea": "\n\n".join(ideas),
        "ideas": ideas,
        "analysis": analysis,
        "candidates": [asdict(c) for c in population],
        "crossover_rounds": crossover_rounds or [],
        "counter_test": counters[0] if counters else None,
        "counter_tests": counters,
        "pool": None if pool is None else [c.id for c in pool],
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


def parse_seed(text: str, source: str) -> dict:
    """A seed from JSON text with every field present. heuristic is required:
    it is generation 0 of a run. A Markdown fence around the JSON, and text a
    model writes before or after it, is removed."""
    text = text.strip()
    # a seed copied from a chat, or written by a model, often keeps its fence
    if "```" in text:
        inner = text.split("```", 1)[1]
        inner = inner.split("\n", 1)[1] if "\n" in inner else ""
        text = inner.split("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]
    try:
        seed = {**SEED_DEFAULTS, **json.loads(text)}
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Seed {source} is not valid JSON: {e.msg} at line {e.lineno}, "
                           f"column {e.colno}") from None
    h = seed["heuristic"]
    if not isinstance(h, dict) or not h.get("formula"):
        raise RuntimeError(f"Seed {source} has no heuristic formula")
    if not isinstance(seed["population"], list):
        raise RuntimeError(f"Seed {source}: population is not a list")
    return seed


def load_seed(path: Path) -> dict:
    """The seed file at `path`, named after the file if it has no name."""
    seed = parse_seed(Path(path).read_text(), str(path))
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
    """The seed's tips as the GUIDANCE section of the idea, variation and
    crossover prompts."""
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
    uses it."""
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


@dataclass
class Run:
    """What every step of a run needs: the configuration, the benchmark, the
    measurement caches and the clock. One object instead of ten parameters."""
    cfg: LoopConfig
    task: str
    template: str
    timeout: int
    run_dir: Path
    queries: list
    baseline: dict
    log: ProgressLog
    rng: random.Random
    deadline: float | None          # time.monotonic() at which the budget ends
    measured: dict = field(default_factory=dict)    # formula_key -> first candidate
    stats: dict = field(default_factory=dict)       # id -> wins, losses, timeouts
    results: dict = field(default_factory=dict)     # id -> backtracks per query
    capped: dict = field(default_factory=dict)      # formula_key -> id of a stopped candidate
    next_id: int = 1
    budget_hit_in: int | None = None    # generation in which the budget ran out
    # the current tips, rendered for the prompts; ideas, variation and crossover
    # follow them (AESAT), and a distillation replaces them
    tips: str = "None."
    # the lessons of earlier runs (tips file); unlike the tips they do not change
    # during the run
    lessons: str = ""

    def new_id(self) -> int:
        cid = self.next_id
        self.next_id += 1
        return cid

    def guidance(self) -> str:
        """What the idea, variation and crossover prompts get as tips: the
        lessons of earlier runs, then the tips of this run."""
        if not self.lessons:
            return self.tips
        return (f"LESSONS FROM EARLIER RUNS ON THIS BENCHMARK:\n{self.lessons}\n\n"
                f"TIPS FROM THIS RUN:\n{self.tips}")

    def measure(self, candidate: Candidate) -> None:
        measure(candidate, self.queries, self.baseline, self.task, self.template,
                self.timeout, self.run_dir, self.measured, self.log, self.stats,
                self.results, self.capped)

    def out_of_time(self) -> bool:
        """Whether the time budget is used up. Checked between steps, so a
        measurement that has started is always finished. The first time it is
        true it is logged, so a generation cut short shows in the log."""
        if self.deadline is None or time.monotonic() < self.deadline:
            return False
        if self.budget_hit_in is None:
            self.budget_hit_in = self.log.generation
            print("time budget used up; the remaining steps are skipped")
            self.log.event("time_budget_reached")
        return True


def build_clients(cfg: LoopConfig) -> dict:
    """One client per role, from the endpoint LoopConfig.models names. Fails
    before the run directory exists if config.py lacks an HTTP endpoint the
    preset uses or the claude binary is missing."""
    clients, missing = {}, []
    for name in sorted({cfg.models[r] for r in cfg.roles()}):
        if name in CLAUDE_CODE_ENDPOINTS:
            if shutil.which("claude") is None:
                missing.append(f"{name}: claude binary not on the PATH")
                continue
            clients[name] = ClaudeCodeAPI(CLAUDE_CODE_ENDPOINTS[name])
        elif name in HTTP_ENDPOINTS:
            attrs = HTTP_ENDPOINTS[name]
            absent = [a for a in attrs if not getattr(Config, a, None)]
            if absent:
                missing.append(f"{name}: {', '.join(absent)} missing in config.py")
                continue
            clients[name] = GPTCallAPI(*(getattr(Config, a) for a in attrs))
        else:
            raise RuntimeError(f"Unknown model endpoint {name!r}; add it to HTTP_ENDPOINTS "
                               f"or CLAUDE_CODE_ENDPOINTS")
    if missing:
        raise RuntimeError("Endpoints this preset uses are not available: " + "; ".join(missing))
    return {r: clients[cfg.models[r]] for r in cfg.roles()}


def one_per_structure(pool: list[Candidate]) -> list[Candidate]:
    """The pool with only the best-scoring formula of each structure, in pool
    order. Variants that differ only in their numbers would otherwise fill the
    pool with one idea."""
    best: dict[str, Candidate] = {}
    for c in pool:
        sig = structure_signature(c.formula)
        if sig not in best or c.score > best[sig].score:
            best[sig] = c
    keep = {id(c) for c in best.values()}
    return [c for c in pool if id(c) in keep]


def add_pool(pool: list[Candidate], new: list[Candidate], cfg: LoopConfig) -> list[Candidate]:
    """add_to_pool for measured candidates, then one formula per structure if
    the preset asks for it."""
    pool = add_to_pool(pool, [c for c in new if c is not None and c.score is not None])
    return one_per_structure(pool) if cfg.one_per_structure else pool


def cap_pool(pool: list[Candidate], cfg: LoopConfig) -> list[Candidate]:
    """At most population_size formulas, the best by score, for presets that
    select by size; without this a generation with no crossover round would let
    the pool grow."""
    if cfg.selection != "size" or len(pool) <= cfg.population_size:
        return pool
    return sorted(pool, key=lambda c: -c.score)[:cfg.population_size]


def prune_median(pool: list[Candidate], fit: dict[int, float]) -> list[Candidate]:
    """Selection of the AESAT paper (Algorithm 3, lines 11-13): every formula
    with fitness at or below the median is dropped, then the best by score is
    added back, so the pool roughly halves each round."""
    med = statistics.median(fit[c.id] for c in pool)
    best = max(pool, key=lambda c: c.score)
    kept = [c for c in pool if fit[c.id] > med]
    if best not in kept:
        kept.append(best)
    return kept


def select(pool: list[Candidate], fit: dict[int, float], cfg: LoopConfig) -> list[Candidate]:
    if cfg.selection == "median":
        return prune_median(pool, fit)
    return prune(pool, fit, cfg.population_size)


def format_tried_ideas(tried: list[Candidate]) -> str:
    """The tried list for explore mode: one line per idea with the best score
    any of its formulas reached, and no formulas. With formulas in view the
    idea model mostly proposes changes to the best one."""
    best: dict[str, float] = {}
    for c in tried:
        if c.origin not in ("variant", "seed", "default") or c.score is None or not c.idea:
            continue
        key = " ".join(c.idea.split())
        best[key] = max(best.get(key, c.score), c.score)
    rows = sorted(best.items(), key=lambda kv: -kv[1])
    return "\n".join(f"score {score:.4f} | {idea[:400]}" for idea, score in rows) or "None yet."


def generate_ideas(n: int, run: Run, api, prompt: str, analysis: str, tips: str,
                   tried: list[Candidate]) -> list[str]:
    """n ideas from the same state, as the paper generates its population: the
    later ideas see the earlier ones of the batch only so they do not repeat
    them, not how they score. In explore mode the tried list holds the ideas
    and their scores but no formulas."""
    show_tried = format_tried_ideas if run.cfg.explore_ideas else format_tried
    ideas = []
    for _ in range(n):
        if run.out_of_time():
            break
        context = analysis
        if ideas:
            context += ("\n\nIDEAS ALREADY PROPOSED IN THIS BATCH (propose something "
                        "different from each of them):\n"
                        + "\n".join(f"- {i.strip()}" for i in ideas))
        idea = api.generate(prompt.format(analysis=context, tips=tips,
                                          tried=show_tried(tried))).strip()
        print(f"IDEA: {idea}")
        run.log.event("idea", idea=idea)
        ideas.append(idea)
    return ideas


def refine(start: Candidate, run: Run, apis: dict, prompts: dict, tried: list[Candidate],
           generation: int, with_counter: bool) -> tuple[list[Candidate], Candidate]:
    """Local refinement of a measured formula (Algorithm 2 of the AESAT paper).

    Each cycle asks for n_variants neighbours of the current winner and
    measures them. With keep_parent a neighbour replaces the winner only if it
    scores at least min_improvement (relative) better; without it (paper) the
    best neighbour always replaces it. "fixed" runs refine_cycles cycles,
    "converge" stops at the first cycle without a new winner, with
    refine_cycles as the cap. Counter variants are asked for in the first cycle
    only: they test the idea, not a setting of it.

    Returns every neighbour generated, in order, and the best formula of the
    family (start included). Without keep_parent the last winner can be worse
    than an earlier one; the pool gets the best one.
    """
    cfg = run.cfg
    current, neighbours = start, []
    best_seen = start
    for cycle in range(1, cfg.refine_cycles + 1):
        if run.out_of_time():
            break
        n_counter = cfg.n_counter if with_counter and cycle == 1 else 0
        history = format_history(current, tried + [start] + neighbours)
        variants = generate_neighbours(
            current, run.stats.get(current.id), history, apis["variation"],
            prompts["variation"], run.task, run.template, generation, run.next_id,
            cfg.n_variants, n_counter, run.guidance())
        run.next_id += len(variants)
        for v in variants:
            v.attempts[0]["cycle"] = cycle
        neighbours += variants

        valid = [v for v in variants if v.formula is not None]
        for v in valid:
            run.measure(v)
        scored = [v for v in valid if v.score is not None]
        if not scored:
            run.log.event("refine_cycle", start_id=start.id, cycle=cycle, winner_id=current.id,
                          n_valid=0, changed=False)
            break

        challenger = max(scored, key=lambda c: c.score)
        if cfg.keep_parent:
            gain = (challenger.score - current.score) / abs(current.score) if current.score else 1.0
            changed = challenger.score > current.score and gain >= cfg.min_improvement
        else:
            changed = True
        if changed:
            current = challenger
        if challenger.score > best_seen.score:
            best_seen = challenger
        print(f"  cycle {cycle}: {len(scored)} measured, winner [{current.id}] {current.score:.4f}"
              + ("" if changed else " (unchanged)"))
        run.log.event("refine_cycle", start_id=start.id, cycle=cycle, winner_id=current.id,
                      n_valid=len(scored), changed=changed)
        if not changed and cfg.refine_mode == "converge":
            break
    return neighbours, best_seen


def lessons_best(lessons: str) -> str:
    """The lines under BEST FORMULAS SO FAR in the lessons file, without the
    list markers. Empty without lessons."""
    rows, inside = [], False
    for line in lessons.splitlines():
        if line.startswith("BEST FORMULAS SO FAR"):
            inside = True
            continue
        if inside:
            if not line.strip():
                break
            if line.strip().startswith("- "):
                rows.append(line.strip()[2:])
    return "\n".join(rows)


def idea_references(run: Run, tried: list[Candidate], best: Candidate) -> str:
    """The reference formulas for the formula and fidelity models: the best
    formulas measured in this run and, with lessons, the best formulas of
    earlier runs. Ideas refer to "the best formula" of the lessons, which the
    formula model would otherwise have to guess."""
    if run.cfg.explore_ideas:
        return ""
    references = format_references(tried, best)
    earlier = lessons_best(run.lessons)
    if earlier:
        references += ("\n\nBEST FORMULAS OF EARLIER RUNS ON THIS BENCHMARK (from the lessons; "
                       "their scores are comparable to the ones above). When the idea refers to "
                       "\"the best formula\", \"the best product\" or \"the proven formula\", it "
                       "means the formula with the highest score in either list; copy the parts "
                       "it keeps exactly:\n" + earlier)
    return references


def run_idea(idea: str, run: Run, apis: dict, prompts: dict, tried: list[Candidate],
             best: Candidate, generation: int) -> tuple[list[Candidate], Candidate | None]:
    """The idea as a base formula, measured and refined. Returns the base with
    all its neighbours (the family) and the winner, None if no formula of the
    idea was measured."""
    references = idea_references(run, tried, best)
    base = translate_idea(idea, apis["formula"], prompts["formula"], prompts["repeat"],
                          apis["fidelity"], prompts["fidelity"], run.task, run.template,
                          generation, run.new_id(), references)
    print(base_status(base))
    run.log.event("base_translated", candidate_id=base.id, ok=base.formula is not None)
    run.measure(base)
    if base.score is None:
        return [base], None
    neighbours, winner = refine(base, run, apis, prompts, tried, generation, with_counter=True)
    valid = [c for c in neighbours if c.formula is not None]
    kinds = [c.kind for c in valid]
    run.log.event("variants_generated", n_variants=len(neighbours), n_valid=len(valid),
                  n_refine=kinds.count("refine"), n_counter=kinds.count("counter"))
    return [base] + neighbours, winner


def format_distill_results(tried: list[Candidate]) -> str:
    """The distinct measured formulas of the run, the best DISTILL_TOP and the
    worst DISTILL_BOTTOM, one line each with what the idea was."""
    seen, rows = set(), []
    for c in sorted((c for c in tried if c.formula and c.score is not None),
                    key=lambda c: -c.score):
        key = formula_key(c.formula)
        if key in seen:
            continue
        seen.add(key)
        rows.append(c)
    if len(rows) > DISTILL_TOP + DISTILL_BOTTOM:
        rows = rows[:DISTILL_TOP] + rows[-DISTILL_BOTTOM:]

    def line(c: Candidate) -> str:
        what = (c.rationale or c.idea or "").replace("\n", " ")
        return (f"id {c.id} | gen {c.generation} | {c.kind or c.origin} | score {c.score:.4f} | "
                f"wrong {c.wrong_answers} | {show(c.formula)}\n  idea: {what[:300]}")
    return "\n".join(line(c) for c in rows) or "None."


def known_from_run(tried: list[Candidate], seed: dict, run_name: str) -> list[dict]:
    """The known formulas for the next seed: the earlier seed's and every
    distinct formula measured in this run, so neither is measured again."""
    out, seen = [], set()
    for k in seed.get("known") or []:
        if k.get("formula") and k.get("score") is not None:
            seen.add(formula_key(k["formula"]))
            out.append(k)
    for c in tried:
        if not c.formula or c.score is None or c.origin == "known":
            continue
        key = formula_key(c.formula)
        if key in seen:
            continue
        seen.add(key)
        out.append({"formula": c.formula, "score": c.score, "wrong_answers": c.wrong_answers,
                    "errors": c.errors, "source": f"{run_name}/{c.id}"})
    return out


def seed_to_prefix(seed: dict, task: str, template: str) -> str | None:
    """The formulas of a distilled seed, which the model writes as S-expressions,
    converted in place to prefix notation, the form seed files and the loop keep.
    Returns the first error, naming the formula it is in, or None; the seed is
    changed only if every formula is valid."""
    entries = [("heuristic", seed["heuristic"])] + [
        (f"population entry {i + 1}", e) for i, e in enumerate(seed["population"])
        if isinstance(e, dict) and e.get("formula")]
    converted = []
    for where, entry in entries:
        prefix, error = check_formula(entry["formula"], task, template)
        if error is not None:
            return f"the formula of the {where}, {entry['formula']}, is invalid: {error}"
        converted.append((entry, prefix))
    for entry, prefix in converted:
        entry["formula"] = prefix
    return None


def distill(run: Run, api, prompt: str, generation: int, tried: list[Candidate],
            analyses: list[str], counters: list[dict], tips: str, seed: dict,
            best: Candidate, pool_size: int) -> dict | None:
    """A new seed written by the distillation model from the results so far:
    start heuristic, population, tips and first analysis. The code adds the
    known formulas, the settings they are valid for, and the best formula so
    far if the model left it out, so neither this run nor a later one started
    from the seed falls behind. None if the model gave no usable seed in
    DISTILL_TRIES tries; the run then goes on unchanged."""
    text = prompt.format(
        results=format_distill_results(tried),
        analyses="\n\n".join(analyses) or "None.",
        counter_tests="\n".join(c["text"] for c in counters if c) or "None.",
        tips=tips, n_population=max(pool_size - 1, 1))
    error = None
    for attempt in range(1, DISTILL_TRIES + 1):
        request = text if error is None else (
            text + f"\n\nYOUR LAST ANSWER WAS REJECTED: {error}\nAnswer with the JSON object only.")
        response = api.generate(request)
        (run.run_dir / f"distill_gen{generation:03d}_try{attempt}.txt").write_text(response)
        try:
            new = parse_seed(response, f"distillation of generation {generation}")
        except RuntimeError as e:
            error = str(e)
            print(f"distillation rejected: {error}")
            continue
        error = seed_to_prefix(new, run.task, run.template)
        if error is not None:
            print(f"distillation rejected: {error}")
            continue
        new.update({
            "name": f"{run.run_dir.name}_gen{generation:03d}",
            "created_from": [run.run_dir.name],
            "distilled_by": api.config.model_name,
            "valid_for": {"benchmark": str(BENCHMARK), "task": run.task,
                          "solver_cmd": run.template, "timeout_s": run.timeout},
            "known": known_from_run(tried, seed, run.run_dir.name),
        })
        starts = {formula_key(e["formula"]) for e in [new["heuristic"]] + new["population"]
                  if isinstance(e, dict) and e.get("formula")}
        if formula_key(best.formula) not in starts:
            new["population"].append({"formula": best.formula, "idea": best.idea,
                                      "basis": "measured", "sources": [best.id]})
        (run.run_dir / f"seed_gen{generation:03d}.json").write_text(json.dumps(new, indent=2))
        return new
    run.log.event("distill_failed", error=error)
    return None


def clean_lessons(response: str) -> str:
    """The lessons text of a response, without a Markdown fence around it and
    without text before the first heading."""
    text = response.strip()
    if "```" in text:
        inner = text.split("```", 1)[1]
        inner = inner.split("\n", 1)[1] if "\n" in inner else ""
        text = inner.split("```", 1)[0].strip()
    start = text.find(LESSON_HEADINGS[0])
    return (text[start:] if start > 0 else text).strip() + "\n"


def extend_lessons(run: Run, api, prompt: str, tried: list[Candidate], best: Candidate,
                   old: str) -> str | None:
    """The lessons file extended by what this run found, written by
    LESSONS_MODEL from the old lessons, the run's measured formulas and its
    last tips. None if no answer had all headings in DISTILL_TRIES tries; the
    old file then stays as it is."""
    text = prompt.format(lessons=old.strip() or "None.", results=format_distill_results(tried),
                         tips=run.tips, best=f"{show(best.formula)}  ->  {best.score:.4f}")
    error = None
    for attempt in range(1, DISTILL_TRIES + 1):
        request = text if error is None else (
            text + f"\n\nYOUR LAST ANSWER WAS REJECTED: {error}\n"
                   "Answer with the complete lessons text only.")
        response = api.generate(request)
        (run.run_dir / f"lessons_try{attempt}.txt").write_text(response)
        new = clean_lessons(response)
        missing = [h for h in LESSON_HEADINGS if h not in new]
        if not missing:
            return new
        error = f"the headings {missing} are missing"
        print(f"lessons rejected: {error}")
    run.log.event("lessons_failed", error=error)
    return None


def seed_pool(new: dict, run: Run, best: Candidate, generation: int) -> list[Candidate]:
    """The seed's heuristic and population as measured candidates. A formula
    the parser rejects is dropped and logged instead of stopping the run. The
    best formula so far is added as itself (distill puts its formula into the
    seed, but here the original keeps its id and lineage)."""
    out = []
    for entry in [new["heuristic"]] + list(new["population"]):
        formula = entry.get("formula") if isinstance(entry, dict) else None
        if not formula:
            continue
        error = validate_heuristic(formula, run.task, run.template)
        if error is not None:
            print(f"  seed formula rejected: {formula}\n{error}")
            run.log.event("seed_formula_rejected", formula=formula, error=error)
            continue
        c = Candidate(id=run.new_id(), generation=generation, origin="seed", parents=[],
                      idea=entry.get("idea") or "", formula=formula, attempts=[],
                      score=None, wrong_answers=None, errors=None, rationale=seed_basis(entry))
        run.measure(c)
        if c.score is not None:
            out.append(c)
    return [best] + out


def main():
    global _active_log
    parser = argparse.ArgumentParser(description="LLM loop for heureka heuristics")
    parser.add_argument("seed", nargs="?", help=f"seed file (default {SEED_FILE.name})")
    parser.add_argument("--preset", default=DEFAULT_PRESET, choices=sorted(PRESETS))
    parser.add_argument("--tips", help="lessons file of earlier runs on this benchmark; "
                                       "shown to the models and extended at the end of the run")
    parser.add_argument("--smoke", action="store_true",
                        help="short test run of the preset on a few queries")
    args = parser.parse_args()
    cfg = get_preset(args.preset, args.smoke)

    task = "DC-PR"
    timeout = 30

    names = ("language", "idea_prompt", "analysis_prompt", "formula_min", "formula_repeat",
             "variation", "crossover", "innovation", "fidelity", "distill", "analysis_explore",
             "lessons")
    # prompts only some presets use
    needed_if = {"distill": bool(cfg.distill_every), "analysis_explore": cfg.explore_ideas}
    raw = {n: read_file(str(PROMPTS / f"{n}.txt")) for n in names}
    missing = [n for n, t in raw.items() if not t and needed_if.get(n, True)]
    if missing:
        raise RuntimeError(f"Could not read the prompt templates {missing}")
    language = raw["language"]
    prompts = {
        "idea": raw["idea_prompt"],
        # explore mode asks the analysis for a direction away from the best formula
        "analysis": raw["analysis_explore"] if cfg.explore_ideas else raw["analysis_prompt"],
        "formula": language + "\n\n" + raw["formula_min"],
        "repeat": language + "\n\n" + raw["formula_repeat"],
        "crossover": language + "\n\n" + raw["crossover"],
        "innovation": language + "\n\n" + raw["innovation"],
        "variation": language + "\n\n" + raw["variation"],
        # the language sits in the middle of this prompt, so it is spliced in rather
        # than prepended; .format later sees it exactly as in the other prompts
        "fidelity": raw["fidelity"].replace("{language}", language),
        "distill": language + "\n\n" + (raw["distill"] or ""),
        "lessons": language + "\n\n" + raw["lessons"],
    }
    templates = {
        "idea_prompt": (prompts["idea"], {"analysis", "tried", "tips"}),
        "formula_min": (prompts["formula"], {"idea"}),
        "formula_repeat": (prompts["repeat"], {"idea", "formula", "errors_in_heuristic",
                                               "previous_attempts"}),
        "variation": (prompts["variation"], {"n_variants", "n_counter", "idea", "formula",
                                             "history", "score", "wrong_answers", "wins",
                                             "losses", "timeouts", "n_queries", "tips"}),
        "crossover": (prompts["crossover"], {"n_hybrids", "population", "tips"}),
        "innovation": (prompts["innovation"], {"population"}),
        "fidelity": (prompts["fidelity"], {"idea", "formula"}),
        "analysis_prompt": (prompts["analysis"], {
            "best_idea", "best_formula", "best_score", "idea", "formula", "score",
            "wrong_answers", "errors", "attempts", "variants", "counter_test",
            "generation_best_origin", "generation_best_formula", "generation_best_score",
            "generation_best_rationale"}),
    }
    templates["lessons"] = (prompts["lessons"], {"lessons", "results", "tips", "best"})
    if cfg.distill_every:
        templates["distill"] = (prompts["distill"], {"results", "analyses", "counter_tests",
                                                     "tips", "n_population"})
    check_templates(templates)

    seed_path = Path(args.seed) if args.seed else SEED_FILE
    if not seed_path.is_absolute() and not seed_path.exists():
        # "seeds/x.json" works from any working directory, e.g. a PyCharm run
        seed_path = Path(__file__).resolve().parent / seed_path
    seed = load_seed(seed_path)
    mismatch = seed_mismatch(seed, BENCHMARK, task, SOLVER_CMD, timeout)
    # seeds and lessons of earlier runs hold prefix formulas; the models see
    # S-expressions everywhere
    tips = show_in_text(render_tips(seed["tips"]))

    tips_path, lessons = None, ""
    if args.tips:
        tips_path = Path(args.tips)
        if not tips_path.is_absolute() and not tips_path.exists():
            tips_path = Path(__file__).resolve().parent / tips_path
        if not tips_path.exists():
            raise RuntimeError(f"Tips file {args.tips} not found")
        lessons = show_in_text(tips_path.read_text().strip())

    clients = build_clients(cfg)
    if shutil.which("claude") is None:
        raise RuntimeError(f"{LESSONS_MODEL} extends the lessons at the end of the run, "
                           f"but the claude binary is not on the PATH")
    lessons_client = ClaudeCodeAPI(CLAUDE_CODE_ENDPOINTS[LESSONS_MODEL])
    run_dir = RESULTS / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{cfg.name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    log = ProgressLog(run_dir)
    _active_log = log
    # every call is logged with role, model and duration for the dashboard
    apis = {role: TimedAPI(client, role, log) for role, client in clients.items()}
    lessons_api = TimedAPI(lessons_client, "lessons", log)
    if lessons:
        # the lessons this run started from; the file itself is extended at the end
        (run_dir / "tips_before.txt").write_text(lessons + "\n")

    (run_dir / "config.json").write_text(json.dumps({
        "started": EXECUTION_START_TIME,
        "benchmark": str(BENCHMARK),
        "task": task,
        "solver_cmd": SOLVER_CMD,
        "timeout_s": timeout,
        "preset": cfg.name,
        "loop": asdict(cfg),
        "counter_min_effect": COUNTER_MIN_EFFECT,
        "max_failures": MAX_FAILURES,
        "workers": WORKERS,
        "query_order": "baseline backtracks, descending",
        "n_references": N_REFERENCES,
        "max_tries": MAX_TRIES,
        "seed": SEED,
        "seed_name": seed["name"],
        "seed_file": str(seed_path),
        "seed_created_from": seed["created_from"],
        "seed_known": 0 if mismatch else len(seed["known"]),
        "tips_file": str(tips_path) if tips_path else None,
        "lessons_model": lessons_client.config.model_name,
        # read from the clients, so the log always shows what was called
        **{f"{role}_model": c.config.model_name for role, c in clients.items()},
    }, indent=2))

    # the prompts steer every candidate, so a run is only reproducible with the
    # versions that produced it
    for name in names:
        if raw[name]:
            (run_dir / f"{name}.txt").write_text(raw[name])
    # the seed steers the run as much as the prompts
    (run_dir / "seed.json").write_text(json.dumps(seed, indent=2))
    log.event("run_started", preset=cfg.name)

    queries = load_queries(BENCHMARK)
    if cfg.smoke_queries:
        queries = queries[:cfg.smoke_queries]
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

    # the budget starts after the baseline, which a GP run measures as well
    deadline = time.monotonic() + cfg.time_budget_s if cfg.time_budget_s else None
    run = Run(cfg=cfg, task=task, template=SOLVER_CMD, timeout=timeout, run_dir=run_dir,
              queries=queries, baseline=baseline, log=log, rng=random.Random(SEED),
              deadline=deadline, tips=tips, lessons=lessons)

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
    run.measured[formula_key(default.formula)] = default
    log.generation = 0
    generation0 = []
    for entry in [seed["heuristic"]] + list(seed["population"]):
        if formula_key(entry["formula"]) == formula_key(DEFAULT_HEURISTIC):
            c = default
            if entry.get("idea"):
                c.idea = entry["idea"]
        else:
            c = Candidate(id=run.new_id(), generation=0, origin="seed", parents=[],
                          idea=entry.get("idea") or "", formula=entry["formula"],
                          attempts=[], score=None, wrong_answers=None, errors=None,
                          rationale=seed_basis(entry))
            run.measure(c)
        if c not in generation0:
            generation0.append(c)
    if default not in generation0:
        # the reference stays in the population as a parent even if the seed
        # does not name it
        generation0.insert(0, default)

    # known results from earlier runs: only into the cache, after generation 0,
    # so the seed formulas themselves are measured again
    if mismatch:
        print(f"seed {seed['name']}: known results ignored, run differs in {mismatch}")
        log.event("seed_known_ignored", differs_in=mismatch)
    else:
        loaded = 0
        for k in known_candidates(seed):
            key = formula_key(k.formula)
            if key not in run.measured:
                run.measured[key] = k
                loaded += 1
        log.event("seed_loaded", seed=seed["name"], known=loaded)

    measured0 = [c for c in generation0 if c.score is not None]
    best = max(measured0, key=lambda c: c.score)
    tried = list(generation0)
    # crossover pool, carried between generations; starts with the seed
    population = cap_pool(add_pool([], sorted(measured0, key=lambda c: -c.score), cfg), cfg)
    analysis = show_in_text(seed["first_analysis"] or FIRST_ANALYSIS)
    write_generation(run_dir, 0, [seed["heuristic"].get("idea") or DEFAULT_IDEA],
                     generation0, analysis, pool=population)

    # what the distillation sees besides the measured formulas
    window_analyses: list[str] = []
    window_counters: list[dict] = []

    generation, stop = 0, None
    while stop is None:
        generation += 1
        if cfg.max_generations and generation > cfg.max_generations:
            stop, generation = "generations", generation - 1
            break
        if run.out_of_time():
            stop, generation = "time budget", generation - 1
            break
        print(f"\n=== generation {generation} ({cfg.name}) ===")
        log.generation = generation
        log.event("generation_started")
        generation_start = time.perf_counter()

        n_ideas = (cfg.ideas_at_start if generation == 1 and cfg.ideas_at_start
                   else cfg.ideas_per_generation)
        ideas = generate_ideas(n_ideas, run, apis["idea"], prompts["idea"], analysis,
                               run.guidance(), tried)

        all_candidates: list[Candidate] = []
        families: list[tuple[list[Candidate], Candidate | None]] = []
        for idea in ideas:
            if run.out_of_time():
                break
            family, winner = run_idea(idea, run, apis, prompts, tried, best, generation)
            families.append((family, winner))
            all_candidates += family
            tried += family

        # only the winner of each idea joins the pool, which carries over from
        # the last generation
        pool = add_pool(population, [w for _, w in families], cfg)

        crossover_rounds = []       # selection record for the generation file
        for rounds in range(1, cfg.crossover_rounds + 1):
            if len(pool) < 2 or run.out_of_time():
                break
            n_hybrids = max(1, len(pool) // 2)
            print(f"crossover round {rounds}: pool {len(pool)}, {n_hybrids} hybrid(s)")

            pool_before = [c.id for c in pool]
            hybrids = generate_hybrids(pool, apis["crossover"], prompts["crossover"], task,
                                       SOLVER_CMD, generation, run.next_id, n_hybrids,
                                       run.guidance(), prompts["repeat"])
            run.next_id += len(hybrids)
            all_candidates += hybrids
            tried += hybrids
            for candidate in hybrids:
                run.measure(candidate)

            entrants = [h for h in hybrids if h.score is not None]
            if cfg.refine_hybrids:
                refined = []
                for h in entrants:
                    if run.out_of_time():
                        refined.append(h)
                        continue
                    neighbours, winner = refine(h, run, apis, prompts, tried, generation,
                                                with_counter=False)
                    all_candidates += neighbours
                    tried += neighbours
                    refined.append(winner)
                entrants = refined
            # a hybrid that repeats a pool member's formula adds nothing to select from
            pool = add_pool(pool, entrants, cfg)

            innovation = parse_innovation(apis["innovation"].generate(
                prompts["innovation"].format(
                    population=format_population(pool, with_idea=False))))
            fit = {c.id: fitness(c.score, innovation.get(c.id, DEFAULT_INNOVATION), run.rng)
                   for c in pool}

            before = len(pool)
            pool = select(pool, fit, cfg)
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
                      hybrids=[c.id for c in hybrids], pool_after=[c.id for c in pool])
        population = cap_pool(pool, cfg)

        measured = [c for c in all_candidates if c.score is not None]
        counters, analyses = [], []
        if measured:
            generation_best = max(measured, key=lambda c: c.score)
            # one analysis per idea, about its winner; the next ideas see them all
            for k, (family, winner) in enumerate(families, 1):
                if winner is None or run.out_of_time():
                    continue
                counter = counter_test(family, run.results)
                if counter:
                    print(f"counter test: {counter['verdict']}")
                    counters.append(counter)
                text = analyse(apis["analysis"], prompts["analysis"], winner, best, family,
                               generation_best, run.results, counter)
                analyses.append(text if len(families) == 1 else f"IDEA {k}:\n{text}")
            if analyses:
                analysis = "\n\n".join(analyses)
                print(f"ANALYSIS: {analysis}")
            if generation_best.score > best.score:
                best = generation_best
                print(f"new best: {best.score:.4f}")
        else:
            generation_best = None
            print("no measured candidate this generation")

        window_analyses += [f"GENERATION {generation}:\n{a}" for a in analyses]
        window_counters += counters
        write_generation(run_dir, generation, ideas, all_candidates,
                         "\n\n".join(analyses) or None, crossover_rounds, counters,
                         pool=population)

        if cfg.distill_every and generation % cfg.distill_every == 0 and not run.out_of_time():
            print(f"distilling after generation {generation}")
            log.event("distill_started")
            new = distill(run, apis["distill"], prompts["distill"], generation, tried,
                          window_analyses, window_counters, run.tips, seed, best,
                          cfg.population_size or len(population) or 2)
            if new is not None:
                # from here on ideas, variation and crossover follow the new tips
                run.tips = show_in_text(render_tips(new["tips"]))
                if cfg.distill_mode == "seed":
                    entrants = seed_pool(new, run, best, generation)
                    population = cap_pool(add_pool([], sorted(entrants, key=lambda c: -c.score),
                                                   cfg), cfg)
                    analysis = show_in_text(new["first_analysis"] or analysis)
                seed = new
                window_analyses, window_counters = [], []
                log.event("distill_applied", seed=new["name"], mode=cfg.distill_mode,
                          pool=[c.id for c in population])

        log.event("generation_finished",
                  seconds=round(time.perf_counter() - generation_start, 3),
                  n_candidates=len(all_candidates),
                  best_score=None if generation_best is None else generation_best.score,
                  run_best_id=best.id, pool=[c.id for c in population])

        if cfg.min_pool and len(population) <= cfg.min_pool:
            stop = "pool converged"
        elif not ideas and not crossover_rounds:
            # nothing can change any more: no new ideas and a pool too small to recombine
            stop = "nothing left to do"

    if run.budget_hit_in is not None and stop != "time budget":
        # the budget ran out inside a generation, which then ended without
        # some of its steps; the other criterion only ended the loop after it
        stop = f"time budget (generation {run.budget_hit_in} cut short)"
    print(f"\nstopped: {stop}")
    print(f"best: generation {best.generation}, id {best.id}, score {best.score}")
    print(best.formula)
    print(f"records in {run_dir}")
    log.generation = generation
    log.event("run_finished", best_id=best.id, best_score=best.score, stop=stop)

    # the lessons for the next run: the old ones extended by what this run found.
    # A smoke run only writes them to the run directory, so it cannot change the file.
    print(f"extending the lessons with {LESSONS_MODEL}")
    new_lessons = extend_lessons(run, lessons_api, prompts["lessons"], tried, best, lessons)
    if new_lessons is None:
        print("no usable lessons; the tips file stays as it is")
        return
    (run_dir / "tips_after.txt").write_text(new_lessons)
    if tips_path and not args.smoke:
        tips_path.write_text(new_lessons)
        print(f"lessons written to {tips_path}")
    else:
        print(f"lessons written to {run_dir / 'tips_after.txt'}")
    log.event("lessons_written", path=str(tips_path) if tips_path and not args.smoke
              else str(run_dir / "tips_after.txt"))


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        # a crash or Ctrl+C still reaches the log, so the dashboard can tell an
        # aborted run from one that is still going
        if _active_log is not None:
            _active_log.event("run_failed", error=repr(e))
        raise