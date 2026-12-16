"""
Graph-level causal impact (GCI) wrappers.

These wrappers expose the explanation functions using the terminology adopted in
the paper, while preserving backward compatibility with the original module
names used during development.
"""

from __future__ import annotations

from .do_explanation import do_explanation_node as gci_node
from .do_explanation import get_do_explanation as get_gci
from .do_explanation import plot_do_explanation as plot_gci

__all__ = ["gci_node", "get_gci", "plot_gci"]
