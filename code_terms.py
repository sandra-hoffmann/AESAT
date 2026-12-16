"""code_terms.py

The run's own copy of heureka, in which a model adds new terms to
heuristic_llm.cpp: copying, building, git history, the checks a change has to
pass, and the call of the model (Claude Code).

Author: Sandra Hoffmann
"""
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

BUILD_CMD = "g++ --std=c++14 -O3 -I /usr/include/eigen3 -o heureka *.cpp"
GIT_USER = ["-c", "user.name=HeurekaLLM", "-c", "user.email=heurekallm@localhost"]
# the only file the model may change
ALLOWED_FILES = {"heuristic_llm.cpp"}
TERM_FILE = "heuristic_llm.cpp"
# a term is a name compared in heuristic_llm.cpp: if (name == "...")
TERM_NAME = re.compile(r'name\s*==\s*"([A-Za-z_][A-Za-z0-9_]*)"')
VALID_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
TERM_TIMEOUT_S = 10          # a term must compute its values on a benchmark instance in this time


# --- the copy and its history ---------------------------------------------------------

def copy_source(source: Path, target: Path) -> None:
    """A fresh copy of the heureka source at `target`, without git history, build
    output and editor files."""
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(
        ".git", "heureka", ".idea", ".DS_Store", "cmake-build-debug"))


def build(folder: Path) -> str | None:
    """Compile the copy. None on success, otherwise the compiler output."""
    result = subprocess.run(BUILD_CMD, shell=True, cwd=folder, capture_output=True, text=True)
    if result.returncode == 0:
        return None
    return result.stderr


def init_repo(folder: Path) -> None:
    """A git repository in the copy with the untouched source as first commit."""
    subprocess.run(["git", "init"], cwd=folder, capture_output=True, text=True, check=True)
    subprocess.run(["git", "add", "-A"], cwd=folder, capture_output=True, text=True, check=True)
    subprocess.run(["git", *GIT_USER, "commit", "-q", "-m", "baseline"], cwd=folder,
                   capture_output=True, text=True, check=True)


def changed_files(folder: Path) -> list[str]:
    """The files that differ from the last commit, new files included."""
    result = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                            cwd=folder, capture_output=True, text=True, check=True)
    return [line[3:] for line in result.stdout.splitlines()]


def reset(folder: Path) -> None:
    """Undo every change since the last commit, new files included. The built
    program is not reset: call build afterwards."""
    subprocess.run(["git", "reset", "--hard", "-q"], cwd=folder, capture_output=True,
                   text=True, check=True)
    subprocess.run(["git", "clean", "-fd", "-q"], cwd=folder, capture_output=True,
                   text=True, check=True)


def commit(folder: Path, message: str) -> None:
    """Keep the current changes as a new commit."""
    subprocess.run(["git", "add", "-A"], cwd=folder, capture_output=True, text=True, check=True)
    subprocess.run(["git", *GIT_USER, "commit", "-q", "-m", message], cwd=folder,
                   capture_output=True, text=True, check=True)


def last_diff(folder: Path) -> str:
    """The change of the last commit, for the run's records."""
    result = subprocess.run(["git", "show", "--format=%s", "HEAD"], cwd=folder,
                            capture_output=True, text=True, check=True)
    return result.stdout


# --- the checks -----------------------------------------------------------------------
# Each check returns None if the change passes it and otherwise an error message,
# which goes back to the model as it is.

def check_files(folder: Path) -> str | None:
    """Only heuristic_llm.cpp may be changed."""
    others = [name for name in changed_files(folder) if name not in ALLOWED_FILES]
    if not others:
        return None
    return (f"only {TERM_FILE} may be changed, but these were changed too: "
            f"{', '.join(others)}")


def term_names(folder: Path) -> set[str]:
    """Every term name heuristic_llm.cpp defines."""
    return set(TERM_NAME.findall((folder / TERM_FILE).read_text()))


def check_names(new: set[str], reserved: set[str]) -> str | None:
    """New term names must be lower case, start with a letter and not collide
    with an existing term or operator."""
    bad = sorted(n for n in new if not VALID_NAME.match(n))
    if bad:
        return (f"term names must be lower case letters, digits and _ and start with a "
                f"letter: {', '.join(bad)}")
    taken = sorted(new & reserved)
    if taken:
        return f"these names are already terms of heureka: {', '.join(taken)}"
    return None


def order(binary: Path, af: Path, arg: int, formula: str, task: str,
          timeout: float = TERM_TIMEOUT_S) -> tuple[list[str] | None, str | None]:
    """The branching order heureka computes for `formula` (-d order), or an
    error. heureka exits with 2 if a value is NaN or infinite."""
    cmd = [str(binary), "-p", task, "-f", str(af), "-a", str(arg), "-H", formula, "-d", "order"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"computing '{formula}' on {af.name} took longer than {timeout} s"
    fails = [l for l in (result.stdout + result.stderr).splitlines() if l.startswith("Fail:")]
    if result.returncode == 2:
        return None, f"'{formula}' gives a NaN or infinite value on {af.name}"
    if result.returncode != 0 or fails:
        detail = "\n".join(fails) or result.stderr.strip() or f"exit code {result.returncode}"
        return None, f"'{formula}' failed on {af.name}: {detail}"
    # the first line is heureka's header, the rest the order
    return result.stdout.splitlines()[1:], None


def check_term(binary: Path, term: str, probes: list[tuple[Path, int]], task: str) -> str | None:
    """A new term parses, computes finite values, takes less than TERM_TIMEOUT_S
    and gives the same order twice on every probe instance."""
    for af, arg in probes:
        start = time.perf_counter()
        first, error = order(binary, af, arg, term, task)
        if error:
            return error
        seconds = time.perf_counter() - start
        second, error = order(binary, af, arg, term, task)
        if error:
            return error
        if first != second:
            return f"'{term}' gives a different order on two runs on {af.name}; it must be deterministic"
        if seconds > TERM_TIMEOUT_S:
            return f"'{term}' took {seconds:.1f} s on {af.name}, more than {TERM_TIMEOUT_S} s"
    return None


def check_default(binary: Path, installed: Path, default: str,
                  probes: list[tuple[Path, int]], task: str) -> str | None:
    """The default heuristic orders the arguments exactly as the installed
    heureka does, so the change did not alter heureka's own terms."""
    for af, arg in probes:
        ours, error = order(binary, af, arg, default, task, timeout=60)
        if error:
            return f"the default heuristic no longer works: {error}"
        theirs, error = order(installed, af, arg, default, task, timeout=60)
        if error:
            raise RuntimeError(f"installed heureka failed on the default heuristic: {error}")
        if ours != theirs:
            return (f"the default heuristic orders the arguments of {af.name} differently "
                    f"than before; heureka's own terms must not change")
    return None


# --- the model ------------------------------------------------------------------------

def run_agent(prompt: str, folder: Path, model: str, timeout_s: int = 1200,
              max_turns: int = 40) -> tuple[str | None, str | None]:
    """Claude Code in `folder` with file tools only and no shell, so it can read
    heureka and edit files there but not run anything. Returns (response, None)
    or (None, error)."""
    cmd = ["claude", "-p", prompt, "--model", model,
           "--permission-mode", "acceptEdits",
           "--allowedTools", "Read,Edit,Write,Glob,Grep",
           "--disallowedTools", "Bash",
           "--max-turns", str(max_turns)]
    try:
        result = subprocess.run(cmd, cwd=folder, capture_output=True, text=True,
                                timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return None, f"the model did not finish within {timeout_s} s"
    if result.returncode != 0:
        return None, (result.stderr or result.stdout or f"exit code {result.returncode}").strip()
    return result.stdout, None


TERM_LINE = re.compile(r"^\**\s*TERM:\s*\**\s*`?([A-Za-z_][A-Za-z0-9_]*)`?\s*[:|-]\s*(.+)$")


def term_descriptions(response: str) -> dict[str, str]:
    """The "TERM: <name>: <description>" lines of the model's answer."""
    out = {}
    for line in response.splitlines():
        m = TERM_LINE.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out
