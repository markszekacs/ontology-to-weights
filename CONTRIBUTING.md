# Contributing

Open an issue with a minimal synthetic ontology, query and expected result. Please do not include private datasets, API credentials or weights. Contributions should include a regression test and keep the distinction between declared graph semantics and neural realization explicit.

Run `python -m unittest discover -s tests -v` from the root after installing the package. Changes to compilers should check both fact-only and rule-only edits, type validation and deterministic snapshot identities.
