# Release checks

Locally verified on Python 3.12:
- editable installation with no dependency download
- 14 unittest cases passed (core, CLI, optional REST API and NumPy residual)
- 30 seeded random graph fixtures compared to independent transitive closure
- synthetic residual example: training loss decreased and count realization switched after the fact edit
- no GPU run, no model download, no remote inference

Not verified here: real Hugging Face model capture, original FP16 benchmark reproduction, GitHub-hosted CI, public deployment, or arbitrary natural-language query planning.
