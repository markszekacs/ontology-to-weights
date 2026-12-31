"""Ontology-to-Weights reference implementation."""
from .core import Engine, Signature, FactModule, RuleModule, O2WError, load_source

__all__ = ["Engine", "Signature", "FactModule", "RuleModule", "O2WError", "load_source"]
__version__ = "0.1.0"
