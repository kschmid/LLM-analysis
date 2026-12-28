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

## Base measurements 0.2.0

Two independent passes checked the implementation against the [base requirements](../architecture/LLM-ANALYSIS.md). The [review regressions](../tests/test_base_review.py) exercise formatted input limits for tools and images, split credentials in streamed packets, the evidence seal at handoff and recovery, conflicting capacity points and reuse after missing responses. They also cover missing numerical positions, malformed batch traces, timed output lengths, cache state, source corpus changes and incompatible replay controls.

The complete 292-test suite passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. The installed wheel ran 25 cases in 28 requests against a loopback HTTP fixture, verified the archive, reused the complete result without another request and exported the measured profile. The 1M-token acceptance test exercises the search with simulated responses. It measures no production model or GPU. The instrumentation interface needs server-side evidence before concurrent residency or actual decode agreement can be established.

## Benchmark preparation 0.3.0

Two independent passes checked [initialization](initialization.md) against the benchmark integration, environments and storage requirements. The [regression tests](../tests/test_initialization.py) cover release and task digests, hidden generation overrides, positional IDs with changed sample contents, package isolation, rejected service scaling and unsupported accelerators, build inputs, missing aliases, space reservation and exact manifest replay. Admission now requires worker confirmation for each prepared manifest. The execution phase supplies that confirmation.

The final 348 tests passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. All 54 preparation checks passed on emulated ARM64 Linux. Ruff, mypy, source distribution and installed-wheel checks passed. In a separate Debian VM, unmodified Harbor 0.31.0 and EvalScope 1.16.0 resolved four synthetic configurations twice with the same checksums. These included a local Docker build, sidecar, separate verifier, restricted network role and a single local multiple-choice example. Published Hub downloads were simulated. This phase verifies preparation and leaves model execution to the runner.
