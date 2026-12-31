# Ontology-to-Weights

**Separate what the system knows from how it reasons and how it communicates.**

A CPU-first, inspectable implementation of factorized knowledge compilation by Mark Szekacs. Bring your own graph or finite typed ontology, query it, replace facts or rules independently, and inspect how answers change. A separate experimental residual module relays an already computed count to a frozen decoder.

```mermaid
flowchart LR
    A["ABox · facts"] --> CA["Fact compiler"]
    T["TBox · rules"] --> CT["Rule compiler"]
    CA --> WA["Fact module"]
    CT --> WT["Rule module"]
    Q["Structured query"] --> X["Exact executor"]
    WA --> X
    WT --> X
    X --> D["Exact answer"]
    X --> R["Optional residual"]
    H["Frozen decoder hidden state"] --> R
    R --> Y["Token prediction"]
```

## Quick start

Python 3.10+, no GPU, API key, account, model download or third-party dependency is needed for the symbolic engine.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -e .
o2w query examples/supply_chain.json examples/queries.jsonl
o2w compare examples/supply_chain.json examples/queries.jsonl examples/patch.json
```

The example is intentionally transparent: a supplier initially reaches two orders. Removing one component-to-product edge changes that supplier's answer to one while the other supplier's answer stays one. The rule module fingerprint remains identical. These are synthetic examples, not paper benchmark results.

| Capability | Interface |
|---|---|
| Typed finite positive Horn ontology | JSON signature, facts, rules |
| Arbitrary binary relations | CSV `subject,predicate,object` |
| Exact relational traversal | `count`, `select`, `exists`; inverse paths with `^` |
| Entailment | `entails`; least fixed point, not open-world falsity |
| Update | Immutable fact snapshots, independently replaceable rules |
| Traceability | Module fingerprints, version conflicts, path-step counts, rule premises |
| Automation | CLI JSON/JSONL batch input and machine-readable JSON output; Python SDK |
| Neural realization | Optional full-vocabulary feature-level residual calibration |
| HF feature capture | Experimental local checkpoint adapter with argmax parity gate |

## Use your own inputs

A JSON ontology declares an explicit fixed signature, ABox assertions and TBox rules.

```json
{
  "signature": {
    "entities": {"a":"Person","b":"Person","c":"Person"},
    "predicates": {"knows":["Person","Person"],"connected":["Person","Person"]}
  },
  "facts": [["knows","a","b"],["knows","b","c"]],
  "rules": [
    {"head":["connected","?x","?z"],
     "body":[["knows","?x","?y"],["knows","?y","?z"]]}
  ]
}
```

A JSON or JSONL query can look like this:

```json
{"id":"example","op":"count","start":"a","path":["knows","knows"]}
```

Use `include_derived: true` to traverse relations derived by rules, or use `op: "entails"` with an `atom` for direct entailment. For CSV import every entity uses a generic type; use typed JSON when type checking matters.

```bash
o2w compile my_ontology.json -o compiled.json
o2w query compiled.json queries.jsonl -o answers.json
o2w patch compiled.json patch.json -o next.json
o2w compare compiled.json queries.jsonl patch.json -o changes.json
o2w query examples/triples.csv examples/csv_queries.json
```

The compile command emits a normalized, version-stamped source document. Loading it recompiles the in-memory modules, rather than loading opaque neural weights. Snapshots are immutable in the Python SDK; JSON output is explicit. Fact updates reject contradictory or absent changes. Use `expected_snapshot` for optimistic concurrency checks. Replacement rules can be supplied under `rules` in a patch, but the signature remains fixed.

## Python SDK

```python
from o2w import Engine, load_source

original = Engine.from_document(load_source("examples/supply_chain.json"))
query = {"op": "count", "start": "s1",
         "path": ["supplies", "used_in", "ordered_in"]}
edited = original.patch(remove=[["used_in", "c1", "p2"]])

assert original.run(query)["answer"] == 2
assert edited.run(query)["answer"] == 1
assert original.rules is edited.rules
print(list(original.compare(edited, [query])))
```

## HTTP API (optional)

```bash
python -m pip install -e ".[api]"
uvicorn o2w.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for interactive OpenAPI documentation. POST JSON to
`/v1/query` with `ontology` (the JSON object) and `queries` (an array of query objects),
or to `/v1/compare` with an additional `patch` object. The service is stateless and
returns machine-readable results with module IDs. This is a local development
server, not an authenticated or rate-limited public production service.

## Experimental neural integration

The paper studies count-conditioned directions applied to a frozen model's pre-final-normalization state:

```math
h' = h + \operatorname{RMS}(h)D_c
```

The optional NumPy implementation trains only the directions using full-vocabulary cross-entropy against supplied frozen RMSNorm and linear head parameters. It is not a new experiment on the paper's model. Counts outside the calibrated table are rejected; deterministic rendering is the correct default for exact numeric outputs.

```bash
python -m pip install -e ".[neural]"
python examples/neural_demo.py
o2w fit-residual decoder.npz training.npz residual.npz --epochs 20 --seed 180
o2w query compiled.json count_queries_with_hidden.jsonl --residual residual.npz
```

Feature files use `hidden [N,H]`, `counts [N]`, `tokens [N]`; decoder files use `head [V,H]`, `norm [H]`, optional `bias [V]`, and `eps`. Each query in residual mode includes the compatible pre-final-RMSNorm `hidden` vector. The executor computes the count automatically; the decoder returns the predicted token ID. Keep calibration, development and test sets separate.

For a compatible local decoder-only checkpoint, the optional HF adapter can capture features:

```bash
python -m pip install -e ".[hf]"
o2w hf-capture /path/to/local-model model.norm calibration.jsonl decoder.npz training.npz
```

Each calibration row contains `prompt` and integer `count`. The user must choose the actual final RMSNorm module path for their checkpoint. The adapter rejects failed full-vocabulary argmax replay and non-single-token count strings. It has not been tested with a real HF checkpoint in this release; model-specific integration may be needed. No model or dataset is downloaded automatically. The generic NumPy and HF adapters are not bitwise replicas of the original FP16 benchmark.

## What this is — and is not

- Exact finite positive Horn closure and explicit relation execution, conditional on the declared source and signature.
- Separate fact/rule compilation with reproducible identities, not arbitrary graph-free internalization in transformer weights.
- A structured query interface, not a universal natural-language parser, OWL reasoner, or production database.
- Grounding is bounded by an explicit budget (default 100,000 attempted instances); large ontologies may need a different engine.
- The neural component realizes a precomputed count, not the graph reasoning itself. No guarantee of arbitrary output correctness or end-to-end compute savings.
- No private benchmark fixtures, model weights, raw predictions, secrets, or third-party dataset exports are included.

See [input contracts](docs/input-format.md), [architecture and verification](docs/architecture.md), and [contributing](CONTRIBUTING.md).

## Development

```bash
python -m unittest discover -s tests -v
```

The GitHub Actions workflow runs the test suite on Python 3.10–3.12 when pushed. The CI status is not claimed before the repository workflow runs.

## Publishing this source release

After reviewing the files and confirming the MIT license, a maintainer can
publish to a new GitHub repository with the official GitHub CLI:

```bash
git init -b main
git add .
git commit -m "Initial Ontology-to-Weights reference implementation"
gh auth login
gh repo create ontology-to-weights --public --source=. --remote=origin --push
```

The last command makes the tracked code publicly accessible under the selected
GitHub account. Do not run it until the release contents have been reviewed.

## Citation

Mark Szekacs, *Ontology-to-Weights: Factorized Knowledge Compilation for Compositional Reasoning in Language Models* (2026), research manuscript. See [CITATION.cff](CITATION.cff). DOI/arXiv ID pending.

MIT license proposed for this code-only release; third-party models and datasets retain their own licenses.
