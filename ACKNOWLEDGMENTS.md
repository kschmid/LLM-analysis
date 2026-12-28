# Acknowledgements

These projects informed the design and earlier experiments. This documentation release includes no third-party implementations, datasets or container images.

## Base capabilities

- [llama-benchy](https://github.com/eugr/llama-benchy) provided speed measurements in earlier experiments.
- [CPython](https://github.com/python/cpython) source and documentation provided inputs for earlier probability checks. The planned standard corpus will use original material.

## Established benchmarking

- [EvalScope](https://github.com/modelscope/evalscope) provides benchmark adapters and evaluation protocols.
- [Harbor](https://github.com/harbor-framework/harbor) provides task orchestration, agent execution and verification for benchmarks including [Terminal-Bench](https://github.com/harbor-framework/terminal-bench).
- [ms-enclave](https://github.com/modelscope/ms-enclave) provides sandbox support for evaluation workloads.
- [LOCA-bench](https://github.com/hkust-nlp/LOCA-bench) provides the long-context agent benchmark and tool environment.

The [attribution requirements](architecture/LLM-ANALYSIS.md#mandatory-attribution-for-reused-code) apply to all future implementations.
