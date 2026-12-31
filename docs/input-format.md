# Input contracts

## Ontology
- `signature.entities`: object from unique nonempty entity IDs to a single type.
- `signature.predicates`: object from predicate names to a nonempty array of argument types. All types must be declared by at least one entity.
- `facts`: arrays `[predicate, argument, ...]`; all arguments must be known, well-typed constants. Set semantics remove duplicates.
- `rules`: objects with `head` and `body`. Each body element is an atom. Variables start with `?`, have one consistent type and every head variable must occur in the body. Empty body allowed only for a ground head. No negation, functions, existential creation, disjunction or numeric arithmetic.
- CSV import reads headers `subject,predicate,object`, treats each entity as the same type, and has no rules by default.

## Query
Required `op`: `count`, `select`, `exists`, or `entails`. The first three require a known `start` and a list `path` of typed binary predicate names. Prefix `^` for inverse traversal. Empty path returns the singleton start. `include_derived` defaults to false. Entailment requires `atom`, and uses full closure. Optional `id` is echoed. For an optional calibrated residual, provide `hidden` as a numeric vector, and use only count queries.

The output includes snapshot SHA-256, fact and rule module SHA-256, answer and trace. Entailment traces show the immediate proof body (empty can mean a source assertion or an unconditional rule). Non-entailment is not logical falsity. A path count is exact only with respect to declared relations. Duplicate paths to the same entity count once.

## Patch
`add` and `remove` list ground atoms and default to empty lists. An optional `expected_snapshot` must match current snapshot. Optional `rules` replaces the TBox independently. A patch cannot modify the schema; rebuild for new entities/types/predicates. Existing snapshots are not modified. CLI outputs a new JSON file when -o is supplied, otherwise prints JSON; a failed invocation emits a diagnostic to stderr and exits 2.
