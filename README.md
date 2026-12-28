# LLM Analysis

LLM Analysis is designed to compare language model deployments across machines, engine versions, quantizations and hosted APIs. A saved measurement should let you reassess a result even after the original endpoint goes offline.

**Project status** · This first version contains the design and implementation requirements. The command examples illustrate the planned interface.

## Two ways to evaluate a deployment

| Question | Where to start |
| --- | --- |
| How much context can the system handle at a given concurrency? Did performance, probabilities or answers change? | [A · Base capabilities and characterization](architecture/LLM-ANALYSIS.md) |
| How does the model perform on established tasks under published conditions? | [B · Established benchmarking](architecture/B-ESTABLISHED-BENCHMARKING.md) |

Both subsystems share measurement records and offline comparison. Comparisons use only compatible points actually measured on both sides. Reports explain what was excluded and why.

See [Acknowledgements](ACKNOWLEDGMENTS.md) for the external projects behind the proposed integrations.
