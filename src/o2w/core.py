"""Finite typed positive Horn compilation and sparse relational execution.

Grounded bodies and heads are sparse coordinate representations of B and H.
Facts and rules are compiled independently against the same finite signature.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

Atom = tuple[str, ...]


class O2WError(ValueError):
    """Invalid or unsupported input."""


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value.startswith("?"):
        raise O2WError(f"Invalid {label}: {value!r}")
    return value


@dataclass(frozen=True)
class Signature:
    entities: Mapping[str, str]
    predicates: Mapping[str, tuple[str, ...]]
    fingerprint: str

    @classmethod
    def compile(cls, data: Mapping[str, Any]) -> Signature:
        entities = dict(data.get("entities", {}))
        raw = dict(data.get("predicates", {}))
        if not entities or not raw:
            raise O2WError("Signature requires nonempty entities and predicates")
        for entity, kind in entities.items():
            _name(entity, "entity")
            _name(kind, "type")
        types = set(entities.values())
        predicates = {}
        for pred, args in raw.items():
            _name(pred, "predicate")
            if not isinstance(args, (list, tuple)) or not args or any(t not in types for t in args):
                raise O2WError(f"Predicate {pred!r} has unknown types or no arguments")
            predicates[pred] = tuple(args)
        obj = {"entities": entities, "predicates": predicates}
        return cls(MappingProxyType(entities), MappingProxyType(predicates), digest(obj))

    def as_dict(self) -> dict:
        return {"entities": dict(self.entities), "predicates": {k: list(v) for k, v in self.predicates.items()}}

    def atom(self, value: Any, *, variables: bool = False) -> Atom:
        if not isinstance(value, (list, tuple)) or not value or not all(isinstance(s, str) for s in value):
            raise O2WError("Atom must be an array such as ['supplies', 's1', 'c1']")
        atom = tuple(value)
        spec = self.predicates.get(atom[0])
        if spec is None or len(atom) != len(spec) + 1:
            raise O2WError(f"Unknown predicate or incorrect arity: {atom}")
        for term, expected in zip(atom[1:], spec):
            if variables and term.startswith("?") and len(term) > 1:
                continue
            if self.entities.get(term) != expected:
                raise O2WError(f"{term!r} must have type {expected!r} in {atom}")
        return atom


@dataclass(frozen=True)
class FactModule:
    signature_id: str
    facts: frozenset[Atom]
    fingerprint: str

    @classmethod
    def compile(cls, signature: Signature, data: Any) -> FactModule:
        if not isinstance(data, (list, tuple, set, frozenset)):
            raise O2WError("Facts must be an array")
        facts = frozenset(signature.atom(a) for a in data)
        return cls(signature.fingerprint, facts, digest([signature.fingerprint, sorted(facts)]))

    def patch(self, signature: Signature, *, add=(), remove=()) -> FactModule:
        if signature.fingerprint != self.signature_id:
            raise O2WError("Signature mismatch")
        additions = {signature.atom(a) for a in add}
        removals = {signature.atom(a) for a in remove}
        if additions & removals:
            raise O2WError("Cannot add and remove the same fact in one patch")
        if removals - self.facts:
            raise O2WError(f"Cannot remove absent fact(s): {sorted(removals - self.facts)}")
        if additions & self.facts:
            raise O2WError(f"Cannot add existing fact(s): {sorted(additions & self.facts)}")
        return FactModule.compile(signature, (self.facts - removals) | additions)


@dataclass(frozen=True)
class RuleModule:
    signature_id: str
    # (body atoms, head) is a sparse representation of B and H; len(body) is k.
    instances: tuple[tuple[tuple[Atom, ...], Atom], ...]
    fingerprint: str
    source: tuple[tuple[Atom, tuple[Atom, ...]], ...]

    @classmethod
    def compile(cls, signature: Signature, rules: Any, *, max_groundings: int = 100_000) -> RuleModule:
        if not isinstance(rules, (list, tuple)) or max_groundings < 1:
            raise O2WError("Rules must be an array; max_groundings must be positive")
        by_type: dict[str, list[str]] = defaultdict(list)
        for e, t in sorted(signature.entities.items()):
            by_type[t].append(e)
        instances = set()
        normalized = []
        attempted = 0
        for rule in rules:
            if not isinstance(rule, dict) or set(rule) != {"head", "body"} or not isinstance(rule["body"], (list, tuple)):
                raise O2WError("Each rule requires exactly head and body")
            head = signature.atom(rule["head"], variables=True)
            body = tuple(sorted(set(signature.atom(a, variables=True) for a in rule["body"])))
            body_vars = {t for atom in body for t in atom[1:] if t.startswith("?")}
            if any(t.startswith("?") and t not in body_vars for t in head[1:]):
                raise O2WError("Head variables must occur in the body")
            var_types: dict[str, str] = {}
            for atom in (*body, head):
                for term, typ in zip(atom[1:], signature.predicates[atom[0]]):
                    if term.startswith("?"):
                        if term in var_types and var_types[term] != typ:
                            raise O2WError(f"Variable {term} has conflicting types")
                        var_types[term] = typ
            variables = sorted(var_types)
            domains = [by_type[var_types[v]] for v in variables]
            size = 1
            for domain in domains:
                size *= len(domain)
            attempted += size
            if attempted > max_groundings:
                raise O2WError(f"Grounding budget exceeded ({max_groundings}); narrow the signature or raise the explicit limit")
            for values in itertools.product(*domains):
                subst = dict(zip(variables, values))
                def ground(atom: Atom) -> Atom:
                    return (atom[0], *(subst.get(x, x) for x in atom[1:]))
                instances.add((tuple(sorted(set(ground(a) for a in body))), ground(head)))
            normalized.append((head, body))
        canonical = tuple(sorted(set(normalized)))
        compiled = tuple(sorted(instances))
        return cls(signature.fingerprint, compiled, digest([signature.fingerprint, compiled]), canonical)

    def source_dicts(self):
        return [{"head": list(head), "body": [list(a) for a in body]} for head, body in self.source]

    def close(self, facts: FactModule) -> tuple[frozenset[Atom], dict[Atom, tuple[Atom, ...]]]:
        if facts.signature_id != self.signature_id:
            raise O2WError("Rule/fact module signature mismatch")
        # Worklist implementation of monotone threshold activation.
        state = set(facts.facts)
        proofs = {a: () for a in state}
        waiting: dict[Atom, list[int]] = defaultdict(list)
        remaining = []
        queue = deque(sorted(state))
        for idx, (body, head) in enumerate(self.instances):
            remaining.append(len(body))
            if not body and head not in state:
                state.add(head); proofs[head] = (); queue.append(head)
            for atom in body:
                waiting[atom].append(idx)
        while queue:
            atom = queue.popleft()
            for idx in waiting.get(atom, ()):
                remaining[idx] -= 1
                body, head = self.instances[idx]
                if remaining[idx] == 0 and head not in state:
                    state.add(head); proofs[head] = body; queue.append(head)
        return frozenset(state), proofs


class Engine:
    """Composable signature, rule module and immutable fact snapshots."""
    def __init__(self, signature: Signature, facts: FactModule, rules: RuleModule):
        if signature.fingerprint != facts.signature_id or signature.fingerprint != rules.signature_id:
            raise O2WError("Compiled modules use different signatures")
        self.signature, self.facts, self.rules = signature, facts, rules
        self.snapshot = digest([signature.fingerprint, facts.fingerprint, rules.fingerprint])
        self._closure = None
        self._index = {}
        self._proofs = None

    @classmethod
    def from_document(cls, doc: Mapping[str, Any], *, max_groundings=100_000) -> Engine:
        if not isinstance(doc, dict):
            raise O2WError("Ontology document must be a JSON object")
        signature = Signature.compile(doc.get("signature", {}))
        return cls(signature, FactModule.compile(signature, doc.get("facts", [])),
                   RuleModule.compile(signature, doc.get("rules", []), max_groundings=max_groundings))

    def to_document(self):
        return {"signature": self.signature.as_dict(), "facts": [list(a) for a in sorted(self.facts.facts)], "rules": self.rules.source_dicts()}

    def patch(self, *, add=(), remove=(), expected_snapshot=None) -> Engine:
        if expected_snapshot is not None and expected_snapshot != self.snapshot:
            raise O2WError("Snapshot conflict: expected version does not match")
        return Engine(self.signature, self.facts.patch(self.signature, add=add, remove=remove), self.rules)

    def with_rules(self, rules, *, max_groundings=100_000) -> Engine:
        return Engine(self.signature, self.facts, RuleModule.compile(self.signature, rules, max_groundings=max_groundings))

    def closure(self) -> frozenset[Atom]:
        if self._closure is None:
            self._closure, self._proofs = self.rules.close(self.facts)
        return self._closure

    def _relations(self, include_derived: bool):
        if include_derived not in self._index:
            rows = defaultdict(set)
            for atom in self.closure() if include_derived else self.facts.facts:
                if len(atom) == 3:
                    p, a, b = atom
                    rows[p, False, a].add(b)
                    rows[p, True, b].add(a)
            self._index[include_derived] = rows
        return self._index[include_derived]

    def run(self, query: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(query, dict):
            raise O2WError("Query must be an object")
        kind = query.get("op")
        result = {"id": query.get("id"), "snapshot": self.snapshot, "fact_module": self.facts.fingerprint, "rule_module": self.rules.fingerprint, "op": kind}
        if kind == "entails":
            atom = self.signature.atom(query.get("atom"))
            yes = atom in self.closure()
            result.update(answer=yes, semantics="entailed" if yes else "not_entailed", trace=[list(a) for a in self._proofs.get(atom, ())])
            return result
        if kind not in {"count", "select", "exists"}:
            raise O2WError(f"Unknown query op: {kind!r}")
        start = query.get("start")
        if not isinstance(start, str) or start not in self.signature.entities:
            raise O2WError(f"Unknown start entity: {start}")
        path = query.get("path")
        if not isinstance(path, list) or not all(isinstance(p, str) and p for p in path):
            raise O2WError("Path must be an array of predicate names; prefix ^ to traverse inverse")
        include_derived = query.get("include_derived", False)
        if not isinstance(include_derived, bool):
            raise O2WError("include_derived must be boolean")
        rows = self._relations(include_derived)
        current, current_type = {start}, self.signature.entities[start]
        trace = [{"start": start, "size": 1}]
        for step in path:
            inverse = step.startswith("^")
            pred = step[1:] if inverse else step
            spec = self.signature.predicates.get(pred)
            if spec is None or len(spec) != 2:
                raise O2WError(f"Unknown or non-binary predicate: {pred}")
            src, dst = spec[::-1] if inverse else spec
            if src != current_type:
                raise O2WError(f"Path type mismatch at {step}: expected {src}, got {current_type}")
            current = {b for a in current for b in rows.get((pred, inverse, a), ())}
            current_type = dst
            trace.append({"step": step, "size": len(current)})
        targets = sorted(current)
        answer = len(targets) if kind == "count" else bool(targets) if kind == "exists" else targets
        result.update(answer=answer, targets=targets, trace=trace, semantics="exact_relative_to_declared_graph")
        return result

    def compare(self, other: Engine, queries):
        if self.signature.fingerprint != other.signature.fingerprint:
            raise O2WError("Cannot compare different signatures")
        for q in queries:
            before, after = self.run(q), other.run(q)
            yield {"id": q.get("id"), "before": before["answer"], "after": after["answer"], "changed": before["answer"] != after["answer"], "before_snapshot": self.snapshot, "after_snapshot": other.snapshot}


def load_source(path: str | Path) -> dict:
    """Load typed JSON or CSV subject,predicate,object triples (one Entity type)."""
    path = Path(path)
    if path.suffix.casefold() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not {"subject", "predicate", "object"} <= set(reader.fieldnames):
                raise O2WError("CSV requires subject,predicate,object headers")
            facts, entities, predicates = [], {}, {}
            for row in reader:
                subject, pred, target = (_name(row[k], k) for k in ("subject", "predicate", "object"))
                entities[subject] = entities[target] = "Entity"
                predicates[pred] = ["Entity", "Entity"]
                facts.append([pred, subject, target])
        return {"signature": {"entities": entities, "predicates": predicates}, "facts": facts, "rules": []}
    return json.loads(path.read_text(encoding="utf-8"))
