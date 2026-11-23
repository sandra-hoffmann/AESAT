"""gp_operators.py

How the GP makes a child: tournament selection of the parents, then exactly one
operator, drawn by its rate (the Field Guide's exclusive scheme). Every operator
copies its parent(s) and returns a new tree; parents are never changed. A child
outside the depth and size limits is drawn again.

Author: Sandra Hoffmann
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from gp_tree import (EXPONENTS, OPERATORS, POWER, Node, depth, positions, random_leaf,
                     random_params, random_tree, size)

MAX_DEPTH = 12      # the LLM loop's formulas reach depth 11
MAX_SIZE = 41       # and 39 nodes
P_INNER = 0.9       # Koza: crossover and mutation points are inner nodes 90% of the time
SUBTREE_DEPTH = 3   # the largest tree a subtree mutation inserts

# operator rates; they add up to 1
RATES = {"crossover": 0.50, "subtree": 0.15, "point": 0.15, "param": 0.15, "shrink": 0.05}


@dataclass
class Child:
    tree: Node
    origin: str          # "crossover" or "mutation"
    kind: str            # the operator: "crossover", "subtree", "point", "param", "shrink"
    parents: list        # the parents' ids


def within_limits(tree: Node) -> bool:
    return depth(tree) <= MAX_DEPTH and size(tree) <= MAX_SIZE


def tournament(population: list, k: int, rng: random.Random, score, nodes):
    """The best of `k` individuals drawn at random; a tie goes to the smaller
    formula, which keeps the formulas from growing without need."""
    contestants = rng.sample(population, min(k, len(population)))
    return max(contestants, key=lambda ind: (score(ind), -nodes(ind)))


def _pick(tree: Node, rng: random.Random):
    """A node of `tree` with its parent and index: an inner node with
    probability P_INNER if the tree has one, else a leaf."""
    found = list(positions(tree))
    inner = [p for p in found if p[0].children]
    leaves = [p for p in found if not p[0].children]
    pool = inner if inner and (not leaves or rng.random() < P_INNER) else leaves
    return rng.choice(pool)


def _replace(tree: Node, parent: Node | None, index: int, new: Node) -> Node:
    """`tree` with the node at (parent, index) replaced by `new`; the root if
    parent is None."""
    if parent is None:
        return new
    parent.children[index] = new
    return tree


def crossover(a: Node, b: Node, rng: random.Random) -> Node:
    """Subtree crossover: a copy of `a` with one subtree replaced by a copy of a
    subtree of `b`."""
    child = a.copy()
    _, parent, index = _pick(child, rng)
    donor, _, _ = _pick(b, rng)
    return _replace(child, parent, index, donor.copy())


def subtree_mutation(a: Node, rng: random.Random) -> Node:
    """A copy of `a` with one subtree replaced by a new random one."""
    child = a.copy()
    _, parent, index = _pick(child, rng)
    new = random_tree(rng, rng.randint(0, SUBTREE_DEPTH), "grow")
    return _replace(child, parent, index, new)


def point_mutation(a: Node, rng: random.Random) -> Node:
    """A copy of `a` in which each node is replaced with probability 1/size (at
    least one node) by a primitive of the same arity: an operator by another
    operator, a leaf by a random leaf. ^ is left as it is, since its exponent
    is not an ordinary operand."""
    child = a.copy()
    found = [p for p in positions(child) if p[0].name != POWER]
    rate = 1 / max(1, len(found))
    chosen = [p for p in found if rng.random() < rate] or [rng.choice(found)]
    for node, parent, index in chosen:
        if node.kind == "op":
            node.name = rng.choice([o for o in OPERATORS if o != node.name])
        else:
            child = _replace(child, parent, index, random_leaf(rng))
    return child


def param_mutation(a: Node, rng: random.Random) -> Node:
    """A copy of `a` with one number changed slightly: a constant multiplied by
    e^N(0, 0.5), a deg weight moved by N(0, 0.2), a path depth by ±1 and a path
    alpha by N(0, 0.1). Without any number in `a`, a point mutation instead."""
    child = a.copy()
    numeric = [n for n, _, _ in positions(child) if n.kind in ("const", "param")]
    if not numeric:
        return point_mutation(a, rng)
    node = rng.choice(numeric)
    if node.kind == "const":
        node.value = float(f"{node.value * math.exp(rng.gauss(0, 0.5)):.3g}")
    elif node.name == "deg":
        i = rng.randrange(2)
        node.params[i] = round(node.params[i] + rng.gauss(0, 0.2), 2)
    else:
        i = rng.randrange(4)
        if i in (0, 2):
            node.params[i] = min(5, max(0, node.params[i] + rng.choice((-1, 1))))
        else:
            node.params[i] = round(min(1.0, max(-1.0, node.params[i] + rng.gauss(0, 0.1))), 2)
    return child


def shrink_mutation(a: Node, rng: random.Random) -> Node:
    """A copy of `a` with one inner node replaced by one of the leaves below it.
    Counters growth; a single leaf stays as it is."""
    child = a.copy()
    inner = [p for p in positions(child) if p[0].children]
    if not inner:
        return child
    node, parent, index = rng.choice(inner)
    leaves = [n for n, _, _ in positions(node) if not n.children]
    return _replace(child, parent, index, rng.choice(leaves).copy())


MUTATIONS = {"subtree": subtree_mutation, "point": point_mutation,
             "param": param_mutation, "shrink": shrink_mutation}


def make_child(population: list, rng: random.Random, score, tree, ident, nodes,
               k: int = 3, rates: dict = RATES, max_tries: int = 20) -> Child:
    """One child of `population`: the operator drawn by `rates`, the parents by
    tournaments of size `k`. `score`, `tree`, `ident` and `nodes` read an
    individual's score, tree, id and size, so the caller decides what an
    individual is. Drawn again until the child is within the limits; after
    `max_tries` the last child is shrunk until it fits."""
    names, weights = zip(*rates.items())
    for _ in range(max_tries):
        op = rng.choices(names, weights)[0]
        first = tournament(population, k, rng, score, nodes)
        if op == "crossover":
            second = tournament(population, k, rng, score, nodes)
            child = Child(crossover(tree(first), tree(second), rng), "crossover", "crossover",
                          [ident(first), ident(second)])
        else:
            child = Child(MUTATIONS[op](tree(first), rng), "mutation", op, [ident(first)])
        if within_limits(child.tree):
            return child
    while not within_limits(child.tree):
        child.tree = shrink_mutation(child.tree, rng)
    return child
