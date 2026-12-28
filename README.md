# LLM Analysis

LLM Analysis is designed to compare language model deployments across machines, engine versions, quantizations and hosted APIs. A saved measurement should let you reassess a result even after the original endpoint goes offline.

**Project status** · This first version contains the design and implementation requirements. The command examples illustrate the planned interface.

## Two ways to evaluate a deployment

| Question | Where to start |
| --- | --- |
| How much context can the system handle at a given concurrency? Did performance, probabilities or answers change? | [A · Base capabilities and characterization](architecture/LLM-ANALYSIS.md) |
| How does the model perform on established tasks under published conditions? | [B · Established benchmarking](architecture/B-ESTABLISHED-BENCHMARKING.md) |

Both subsystems share measurement records and offline comparison. Comparisons use only compatible points actually measured on both sides. Reports explain what was excluded and why.

## Example configurations

These synthetic YAML files illustrate the proposed configuration format. The domains are placeholders and the benchmark is fictional. No live service or local installation is required to read the examples.

- **A** · The [hosted endpoint profile](examples/hosted.yaml) declares 65,536 tokens for one request and 16,384 per request at six concurrent requests. A CPU-only client can probe these boundaries.
- **B** · The [execution plan](examples/plan.yaml) assigns one draw to the same endpoint. The [worker inventory](examples/workers.yaml) offers ARM64 and x86-64 hosts. Only worker-b meets the [benchmark definition](examples/benchmark.yaml) because its verifier requires x86-64. Removing worker-b blocks this draw and leaves other work eligible.

See [Acknowledgements](ACKNOWLEDGMENTS.md) for the external projects behind the proposed integrations.
