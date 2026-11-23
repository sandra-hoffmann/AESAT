"""gp_tree.py

Formulas of the heureka expression language as trees, for the GP: parsing and
printing in prefix notation, size and depth, and random trees for the initial
population (ramped half-and-half). The primitive set is the one in
prompt_af/language.txt, so GP and the LLM loop search the same language.

Author: Sandra Hoffmann
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

OPERATORS = ("+", "-", "*", "/")
POWER = "^"
# the exponent of ^ is always one of these constants: a free exponent makes the
# values explode or turn negative bases into NaN
EXPONENTS = (-1.0, 0.5, 2.0, 3.0)
TERMS = ("scc", "indeg", "outdeg", "inpath", "outpath", "pm", "extdegrat", "cb", "ceig")
# parameter counts of the terms with parameters
PARAM_TERMS = {"deg": 2, "path": 4}

# ranges of the random parts
CONST_LOG10 = (-2.0, 3.0)    # |constant| between 0.01 and 1000, log-uniform
DEG_WEIGHT = (-2.0, 2.0)
PATH_DEPTH = (0, 5)
PATH_ALPHA = (-0.5, 0.5)     # language.txt: keep |alpha| below 1 / average degree
# shares of the leaf kinds when a leaf is drawn
P_TERM, P_PARAM = 0.6, 0.2   # the rest is a constant
P_POWER = 0.1                # share of ^ among the inner nodes


@dataclass
class Node:
    """One node: an operator with two children, a term, a term with
    parameters (`params`), or a constant (`value`)."""
    kind: str                       # "op", "term", "param", "const"
    name: str = ""                  # operator or term name; "" for a constant
    value: float = 0.0              # constants only
    params: list = field(default_factory=list)
    children: list = field(default_factory=list)

    def copy(self) -> "Node":
        return Node(self.kind, self.name, self.value, list(self.params), [c.copy() for c in self.children])


def fmt(x: float) -> str:
    """A number as heureka reads it, short and without exponent notation in the
    ranges used here."""
    if float(x).is_integer():
        return str(int(x))
    return f"{x:.4g}"


def to_prefix(node: Node) -> str:
    """The formula in heureka's prefix notation."""
    if node.kind == "op":
        return " ".join([node.name] + [to_prefix(c) for c in node.children])
    if node.kind == "param":
        return " ".join([node.name] + [fmt(p) for p in node.params])
    if node.kind == "const":
        return fmt(node.value)
    return node.name


def parse(formula: str) -> Node:
    """A formula as a tree. Accepts every formula heureka parses, including
    terms the GP does not draw itself (seed formulas). Raises ValueError for one
    that is incomplete or has tokens left over."""
    tokens = formula.split()
    pos = 0

    def take() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"formula ended early: {formula!r}")
        pos += 1
        return tokens[pos - 1]

    def node() -> Node:
        tok = take()
        if tok in OPERATORS or tok == POWER:
            return Node("op", tok, children=[node(), node()])
        if tok in PARAM_TERMS:
            return Node("param", tok, params=[_number(take()) for _ in range(PARAM_TERMS[tok])])
        try:
            return Node("const", value=float(tok))
        except ValueError:
            return Node("term", tok)

    tree = node()
    if pos != len(tokens):
        raise ValueError(f"tokens left over after the formula: {' '.join(tokens[pos:])!r}")
    return tree


def _number(tok: str) -> float:
    value = float(tok)
    return int(value) if value.is_integer() else value


def size(node: Node) -> int:
    """Number of nodes; a term with parameters counts as one."""
    return 1 + sum(size(c) for c in node.children)


def depth(node: Node) -> int:
    """Depth of the tree; a single leaf has depth 0."""
    return 1 + max(depth(c) for c in node.children) if node.children else 0


def positions(node: Node, parent: Node | None = None, index: int = 0):
    """Every node with its parent and its index among the parent's children,
    depth first. The exponent of a ^ is left out: it is fixed to EXPONENTS, so
    crossover and mutation never touch it."""
    yield node, parent, index
    for i, child in enumerate(node.children):
        if node.name == POWER and i == 1:
            continue
        yield from positions(child, node, i)


# --- random parts --------------------------------------------------------------------

def random_constant(rng: random.Random) -> float:
    magnitude = 10 ** rng.uniform(*CONST_LOG10)
    return float(f"{magnitude:.3g}") * rng.choice((-1, 1))


def random_params(rng: random.Random, name: str) -> list:
    if name == "deg":
        return [round(rng.uniform(*DEG_WEIGHT), 2) for _ in range(2)]
    return [rng.randint(*PATH_DEPTH), round(rng.uniform(*PATH_ALPHA), 2),
            rng.randint(*PATH_DEPTH), round(rng.uniform(*PATH_ALPHA), 2)]


def random_leaf(rng: random.Random) -> Node:
    r = rng.random()
    if r < P_TERM:
        return Node("term", rng.choice(TERMS))
    if r < P_TERM + P_PARAM:
        name = rng.choice(sorted(PARAM_TERMS))
        return Node("param", name, params=random_params(rng, name))
    return Node("const", value=random_constant(rng))


def random_inner(rng: random.Random, child) -> Node:
    """An operator node whose operands come from `child()`; for ^ the exponent
    is one of EXPONENTS."""
    if rng.random() < P_POWER:
        return Node("op", POWER, children=[child(), Node("const", value=rng.choice(EXPONENTS))])
    return Node("op", rng.choice(OPERATORS), children=[child(), child()])


def random_tree(rng: random.Random, max_depth: int, method: str) -> Node:
    """A random tree of at most `max_depth`: "full" has every leaf at max_depth,
    "grow" stops at random (Field Guide, ch. 2.2)."""
    def build(d: int) -> Node:
        if d == 0:
            return random_leaf(rng)
        if method == "grow" and d < max_depth and rng.random() < 0.3:
            return random_leaf(rng)
        return random_inner(rng, lambda: build(d - 1))
    return build(max_depth)


def ramped_half_and_half(rng: random.Random, n: int, min_depth: int = 2, max_depth: int = 5) -> list[Node]:
    """`n` random trees, the depths min_depth..max_depth in turn, each depth half
    full and half grow."""
    depths = list(range(min_depth, max_depth + 1))
    return [random_tree(rng, depths[i % len(depths)], "full" if (i // len(depths)) % 2 == 0 else "grow")
            for i in range(n)]
