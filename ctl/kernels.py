"""
Kernel tree representation and enumeration.

KernelNode is the immutable, hashable tree that the grammar and search
code work with.  Conversion to/from sklearn kernel objects is one-way
clean: to_sklearn() always produces fresh objects with default hypers.

Enumeration generates the full unambiguous structure space up to a depth
limit using the same base set as the thesis: RBF, PER, LIN.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Tuple, Iterator
from functools import cached_property

from sklearn.gaussian_process.kernels import (
    RBF, Matern, ExpSineSquared, DotProduct, WhiteKernel,
    ConstantKernel, Sum, Product,
)

# ── Base kernel names ──────────────────────────────────────────────────────────
BASE_KERNELS = ("RBF", "PER", "LIN")   # matches thesis
OPS = ("SUM", "PROD")


@dataclass(frozen=True)
class KernelNode:
    """Immutable, hashable kernel tree node."""
    name: str                                 # base kernel or "SUM"/"PROD"
    children: Tuple["KernelNode", ...] = ()   # empty for base kernels

    @cached_property
    def depth(self) -> int:
        if not self.children:
            return 0
        return 1 + max(c.depth for c in self.children)

    @cached_property
    def n_leaves(self) -> int:
        if not self.children:
            return 1
        return sum(c.n_leaves for c in self.children)

    def is_base(self) -> bool:
        return len(self.children) == 0

    def __repr__(self) -> str:
        if not self.children:
            return self.name
        sep = "+" if self.name == "SUM" else "×"
        parts = [repr(c) for c in self.children]
        return f"({parts[0]}{sep}{parts[1]})"

    def canonical(self) -> "KernelNode":
        """Return canonical form: sort children of SUM/PROD so A+B == B+A."""
        if not self.children:
            return self
        cs = tuple(sorted((c.canonical() for c in self.children),
                           key=lambda x: repr(x)))
        return KernelNode(self.name, cs)


# ── Kernel enumeration ─────────────────────────────────────────────────────────

def enumerate_structures(max_depth: int = 4,
                         base_kernels: Tuple[str, ...] = BASE_KERNELS,
                         ) -> list[KernelNode]:
    """
    Enumerate all distinct kernel structures (canonical form) up to max_depth.
    Uses ordered tree enumeration then deduplicates by canonical form.
    """
    seen: set[KernelNode] = set()
    result: list[KernelNode] = []

    def _gen(d: int) -> Iterator[KernelNode]:
        for b in base_kernels:
            yield KernelNode(b)
        if d == 0:
            return
        for op in OPS:
            for left in _gen(d - 1):
                for right in _gen(d - 1):
                    yield KernelNode(op, (left, right))

    for node in _gen(max_depth):
        canon = node.canonical()
        if canon not in seen:
            seen.add(canon)
            result.append(canon)

    return result


# ── sklearn conversion ─────────────────────────────────────────────────────────

def to_sklearn(node: KernelNode):
    """Convert a KernelNode to a fresh sklearn kernel with default parameters."""
    if node.name == "RBF":
        return RBF(length_scale=1.0)
    elif node.name == "PER":
        return ExpSineSquared(length_scale=1.0, periodicity=2.0)
    elif node.name == "LIN":
        return DotProduct(sigma_0=1.0)
    elif node.name == "MAT":
        return Matern(length_scale=1.0, nu=1.5)
    elif node.name == "SUM":
        return to_sklearn(node.children[0]) + to_sklearn(node.children[1])
    elif node.name == "PROD":
        return to_sklearn(node.children[0]) * to_sklearn(node.children[1])
    else:
        raise ValueError(f"Unknown kernel: {node.name}")


def from_sklearn(k) -> KernelNode:
    """Parse a fitted sklearn kernel into a KernelNode."""
    name = type(k).__name__
    if name == "RBF":
        return KernelNode("RBF")
    elif name == "ExpSineSquared":
        return KernelNode("PER")
    elif name == "DotProduct":
        return KernelNode("LIN")
    elif name == "Matern":
        return KernelNode("MAT")
    elif name in ("WhiteKernel", "ConstantKernel"):
        return KernelNode("RBF")  # collapse noise/constant to RBF for grammar
    elif name == "Sum":
        params = k.get_params()
        return KernelNode("SUM", (from_sklearn(params["k1"]),
                                  from_sklearn(params["k2"])))
    elif name == "Product":
        params = k.get_params()
        return KernelNode("PROD", (from_sklearn(params["k1"]),
                                   from_sklearn(params["k2"])))
    else:
        return KernelNode("RBF")
