# Implementation reviews

Each phase uses an independent review against the architecture, followed by fixes and a retest. All checks described here use isolated inputs.

## Shared core 0.1.2

The initial review of `f430b04` ran the original 186 tests and reproduced failures outside that suite. A second review exercised the staged corrections. See the [regression cases](../tests/test_core_review.py) and [operating notes](core.md#operating-notes-from-the-first-review).

| Area | Corrections and evidence |
| --- | --- |
| Evidence and restart | Check pending receipt digests and recovered worker reports, reconcile leftover hard links, preserve unknown writes, move large CSV measurements to receipt references and verify copied receipts against committed grades. A fault injected during publication leaves staging intact. |
| Admission | Honor binding minima and native image platforms. Isolate unsupported items. Distinguish lost static capacity from temporary pressure. Require review after unbounded impairment. Recompute the feasible concurrent group after reuse, serialization and recovery. |
| Identity | Check deployment before dispatch, exclude private and routing fields, and distinguish executor changes, effective context and protocol budgets. |
| Operator controls | Hold admission through a global drain. Preserve endpoint incident resolution across plans and archive transfers. Exclude disputed grades from reuse. |

All 221 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. Ruff and mypy passed. Paused runs from 0.1.0 and 0.1.1 completed with both original and new grades verified. The independent reviews used synthetic jobs. This phase did not exercise a live inference server or benchmark queue.
