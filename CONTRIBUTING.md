# Contributing

Useful contributions include independent reproduction reports, minimal failing
examples, model adapters, and a new declared task partition for a concrete
control hypothesis. Please open an issue with the expected and observed behavior,
platform, source revision, model hashes, command and relevant episode records.
The [reproduction template](docs/REPRODUCTION_REPORT_TEMPLATE.md) is a starting point.

The reported v1 and v2 evaluations are immutable evidence. Do not edit their
weights, frozen source manifests, task records, or outcome logs to accommodate a
new method. Implement new experiments in a separate module or branch, declare a
new evaluation panel, and report training and planning costs. Keep forecast
accuracy, control success, and disturbance recovery claims separate.

For the published snapshot, run `python3 release_tools/verify_release.py` and,
after installing the locked environment, `uv run python -m unittest discover -s
tests -q`. Include focused tests for behavioral changes. The GitHub integrity
workflow checks the release evidence; it does not rerun the expensive model
evaluation. Model-loading checks require the official upstream downloads.

Keep public path normalization in a derived export with before/after hashes.
Historical audit receipts refer to the original experiment bytes; do not rewrite
them to make a new export appear to be the original measurement. Preserve upstream
notices and distinguish source-code licenses from checkpoint licenses.

AI assistance is used in this project. Contributors should review generated
changes and disclose material assistance in their contribution description.
