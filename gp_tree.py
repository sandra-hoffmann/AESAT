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
import re
from dataclasses import dataclass, field

OPERATORS = ("+", "-", "*", "/")
POWER = "^"
# the exponent of ^ is always one of these constants: a free exponent makes the
# values explode or turn negative bases into NaN
EXPONENTS = (-1.0, 0.5, 2.0, 3.0)
TERMS = ("scc", "indeg", "outdeg", "inpath", "outpath", "pm", "extdegrat", "cb", "ceig")
# parameter counts of the terms with parameters
PARAM_TERMS = {"deg": 2, "path": 4}
# terms without parameters that a model added to heureka during this run
# (heureka_code_main.py); parse_sexpr accepts them next to TERMS
ADDED_TERMS: set[str] = set()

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


# --- S-expressions --------------------------------------------------------------------
# The notation the LLM translator writes: every operator and every term with
# parameters in parentheses, (+ (* 5 (path 0 0 3 0.4)) (* -1 ceig)). The
# parentheses make the operand count visible, so an error can name the group it
# is in instead of a token position in the prefix string.

_SEXPR_TOKEN = re.compile(r"\(|\)|[^\s()]+")
# operators that take any number of operands in an S-expression; a weighted sum
# or a product is then a plain list, with no operator count to get wrong
VARIADIC = ("+", "*")


class FormulaError(ValueError):
    """An S-expression that is not a valid formula. The message names the group
    the error is in, so it can be passed back to the translator as it is."""


def _as_number(tok: str) -> float | None:
    try:
        value = float(tok)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_sexpr(text: str, terms=None) -> Node:
    """An S-expression as a tree. `terms` is the set of valid terms without
    parameters, by default TERMS and the terms added in this run; a symbol
    outside it is an error, unlike in `parse`, so a typo is caught here and not
    only in heureka."""
    if terms is None:
        terms = set(TERMS) | ADDED_TERMS
    tokens = [(m.group(), m.start()) for m in _SEXPR_TOKEN.finditer(text)]
    if not tokens:
        raise FormulaError("the formula is empty")
    pos = 0

    def read():
        """One item: an atom (token, start, end) or a group (items, start, end)."""
        nonlocal pos
        tok, start = tokens[pos]
        pos += 1
        if tok == ")":
            raise FormulaError(f"unexpected ')' at position {start}")
        if tok != "(":
            return tok, start, start + len(tok)
        items = []
        while True:
            if pos >= len(tokens):
                raise FormulaError(f"the '(' at position {start} is never closed: "
                                   f"{text[start:].strip()!r}")
            if tokens[pos][0] == ")":
                end = tokens[pos][1] + 1
                pos += 1
                return items, start, end
            items.append(read())

    item = read()
    if pos != len(tokens):
        if tokens[pos][0] == ")":
            raise FormulaError(f"unexpected ')' at position {tokens[pos][1]}: one "
                               f"closing parenthesis too many")
        rest = text[tokens[pos][1]:].strip()
        raise FormulaError(f"text left over after the formula: {rest!r}. The whole "
                           f"formula must be one expression in one pair of parentheses")

    def snippet(it) -> str:
        return text[it[1]:it[2]]

    def convert(it) -> Node:
        content = it[0]
        if isinstance(content, str):
            value = _as_number(content)
            if value is not None:
                return Node("const", value=value)
            if content in terms:
                return Node("term", content)
            if content in OPERATORS or content == POWER:
                raise FormulaError(f"operator '{content}' outside parentheses: write "
                                   f"({content} a b)")
            if content in PARAM_TERMS:
                n = PARAM_TERMS[content]
                raise FormulaError(f"'{content}' takes {n} parameters and needs "
                                   f"parentheses: ({content} " + " ".join(["x"] * n) + ")")
            raise FormulaError(f"unknown symbol '{content}'")

        group = snippet(it)
        if not content:
            raise FormulaError(f"empty parentheses at position {it[1]}")
        name, args = content[0][0], content[1:]
        if not isinstance(name, str):
            raise FormulaError(f"{group!r}: a group must start with an operator or "
                               f"a term with parameters, not with '('")

        if name in VARIADIC:
            children = [convert(a) for a in args]
            if len(children) < 2:
                raise FormulaError(f"{group!r}: '{name}' needs at least 2 operands, "
                                   f"got {len(children)}")
            # (+ a b c) becomes + a + b c: right-nested, the shape to_sexpr flattens
            node = Node("op", name, children=children[-2:])
            for child in reversed(children[:-2]):
                node = Node("op", name, children=[child, node])
            return node

        if name in OPERATORS or name == POWER:
            children = [convert(a) for a in args]
            if len(children) != 2:
                raise FormulaError(f"{group!r}: '{name}' needs exactly 2 operands, got "
                                   f"{len(children)}")
            return Node("op", name, children=children)

        if name in PARAM_TERMS:
            n = PARAM_TERMS[name]
            if len(args) != n:
                raise FormulaError(f"{group!r}: '{name}' needs {n} parameters, got "
                                   f"{len(args)}")
            params = []
            for a in args:
                value = _as_number(a[0]) if isinstance(a[0], str) else None
                if value is None:
                    raise FormulaError(f"{group!r}: the parameters of '{name}' must "
                                       f"be numbers, got {snippet(a)!r}")
                params.append(int(value) if value.is_integer() else value)
            return Node("param", name, params=params)

        if name in terms:
            raise FormulaError(f"{group!r}: '{name}' has no parameters, write it "
                               f"without parentheses")
        if _as_number(name) is not None:
            raise FormulaError(f"{group!r}: a group must start with an operator or "
                               f"a term with parameters, not with a number")
        raise FormulaError(f"{group!r}: unknown symbol '{name}'")

    return convert(item)


def to_sexpr(node: Node) -> str:
    """The formula as an S-expression, the notation of the translation prompt.
    A chain of + or * nested in the right operand is written as one list,
    + a + b c as (+ a b c); parse_sexpr builds the same tree from it."""
    if node.kind == "op":
        operands = [node.children[0]]
        rest = node.children[1]
        while node.name in VARIADIC and rest.kind == "op" and rest.name == node.name:
            operands.append(rest.children[0])
            rest = rest.children[1]
        operands.append(rest)
        return "(" + " ".join([node.name] + [to_sexpr(c) for c in operands]) + ")"
    if node.kind == "param":
        return "(" + " ".join([node.name] + [fmt(p) for p in node.params]) + ")"
    if node.kind == "const":
        return fmt(node.value)
    return node.name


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



# --- formulas in prompts ----------------------------------------------------
# The loop keeps formulas in prefix notation; the models read and write
# S-expressions. These write stored formulas, and texts that contain them, for
# a prompt.

PREFIX_START = OPERATORS + (POWER,)
MIN_SPAN = 3        # shortest formula with an operator: "* 2 scc"


def show_in_text(text: str) -> str:
    """`text` with every prefix formula in it written as an S-expression. For
    texts that mix prose and formulas, the lessons file and the tips, which
    earlier runs wrote in prefix notation. A formula is the shortest run of
    tokens from an operator on that parses completely and uses only known terms;
    anything else stays as it is."""
    out = []
    for line in text.split("\n"):
        tokens = line.split(" ")
        i, words = 0, []
        while i < len(tokens):
            tick = "`" if tokens[i].startswith("`") else ""
            span = None
            # "-" or "*" before anything else on the line is a list marker
            bullet = tokens[i] in ("-", "*") and not any(words)
            if not bullet and tokens[i][len(tick):] in PREFIX_START:
                span = _prefix_span([tokens[i][len(tick):]] + tokens[i + 1:], 0)
            if span is None:
                words.append(tokens[i])
                i += 1
                continue
            length, sexpr = span
            words.append(tick + sexpr)
            i += length
        out.append(" ".join(words))
    return "\n".join(out)


def _prefix_span(tokens: list[str], start: int) -> tuple[int, str] | None:
    """(end, S-expression) for the formula starting at tokens[start], None if
    no complete formula starts there. Trailing punctuation of the last token
    (a comma or full stop in prose, a closing backtick) is kept after the
    S-expression."""
    for end in range(start + MIN_SPAN, len(tokens) + 1):
        last = tokens[end - 1]
        core = last.rstrip(".,;:)`")
        if not core:
            continue
        candidate = " ".join(tokens[start:end - 1] + [core])
        try:
            sexpr = to_sexpr(parse(candidate))
            parse_sexpr(sexpr)          # rejects words parse takes for terms
        except (ValueError, RecursionError):
            continue
        return end, sexpr + last[len(core):]
    return None


def show(formula: str | None) -> str:
    """A stored prefix formula as the S-expression the prompts use. Text that is
    not a valid prefix formula, such as a rejected LLM answer, is returned as it
    is, so the model sees what it wrote."""
    if not formula:
        return formula or ""
    try:
        return to_sexpr(parse(formula))
    except ValueError:
        return formula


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
