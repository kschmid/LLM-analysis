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

## Native execution 0.4.0

Two independent passes checked [execution and recovery](execution.md). The [execution](../tests/test_native_execution.py), [relay](../tests/test_native_relay.py) and [container](../tests/test_container_guard.py) tests cover request and grade attribution, malformed or partial native reports, cancellation during collection, conflicting scores, inherited limits, credential handling, delayed ownership release, late OOM events and task-specific image availability. After review, a missing image alias blocks only its own selections. A changed installation invalidates qualification.

All 470 tests passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. In an isolated Debian VM, unmodified EvalScope 1.16.0 and Harbor 0.31.0 completed seven synthetic jobs. Verification checked 1,087 archived files, including evidence for a valid zero. The test covered a loopback model, reference agent, independent verifier, sidecar, restricted egress and local build. Separate runs exercised immediate pause, resume, cancellation, abrupt scheduler loss and restart. Under controlled memory pressure, the agent, sidecar and verifier reached their own RAM limits with zero swap while the VM retained swap. The policy survived reboot. No live benchmark queue or production endpoint participated.

All 119 execution checks passed on emulated ARM64 Linux. Ruff, mypy and the guide example passed. The installed wheel passed the timed plan and the 25-case base measurement, reuse and profile export check.

## EvalScope media and grading 0.4.1

The independent review found gaps in source coverage, native configuration, script attribution, image provenance and recovery from incomplete writes. A second review reproduced an interrupted report that hid four completed zeroes. The final review confirmed the fixes with 125 focused tests and separate recovery probes. [Regression tests](../tests/test_enclave.py) now check source records, embedded media, targets, instrument units and ranges, one problem per sandbox, cumulative prompts, executed step and test selection, script hashes, clocks and both score denominators.

All 583 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The isolated Linux checks used real EvalScope 1.16.0 and ms-enclave 0.0.9 with synthetic data and a loopback model. KINA, MMMU-Pro and MeasureBench completed together. Two independent SciCode-Verified problems produced problem scores of zero and one and step pass rates of 50% and 100%. Rebuilding their prompt evidence from separate copies reproduced both grades without contacting a model. Each original archive verified 66 files.

The seven-job Harbor and EvalScope regression run revealed that the kernel capability probe requires automatic removal. Only that short-lived diagnostic now receives the exception. The restricted task passed its isolated rerun with 162 verified files. Graded containers retain their normal evidence and cleanup checks.

All 230 focused native checks passed on emulated ARM64 Linux. Ruff, mypy, source distribution, installed wheel, scheduler, loopback measurement, reuse, profile export and guide checks passed.

## LOCA tool environments 0.4.2

Three independent passes checked the [LOCA adapter](execution.md) and [regressions](../tests/test_loca.py). Fixes cover missing tool servers, excess batched calls, native retries, command identity, incomplete evidence, provider errors, budget exhaustion and the distinction between an episode deadline and an interrupted request. The final review reran 141 focused tests and separately checked the last permitted call.

All 725 tests passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. The installed wheel passed the scheduler and base measurement checks. The isolated Linux VM used unmodified EvalScope, ms-enclave and LOCA code. Initialization resolved 75 selections. After preparing dependencies for offline use, 14 of 15 environments exposed the required tools in isolated checks. A Canvas episode counted one tool call across three model requests including one discarded blank response. Its archive verified 56 files. A separate reduced A/B fixture produced one valid zero and one ungraded episode timeout with 82 files verified.

The full-size A/B environment exhausted the default 4 GiB without swap during setup. That attempt has no grade. The reduced fixture validates the runner and does not establish a safe memory requirement for the published workload. An environment-specific RAM change must be declared and recorded separately.

All 141 LOCA tests passed on emulated ARM64 Linux. Ruff, mypy, source distribution, installation, archive reuse, profile export and guide checks passed.

## Progress and telemetry 0.5.0

The independent review found incorrect solo estimates for parallel work, missing incident and intervention details, stale worker readings during a global drain, lost zero rates and missing native clock scopes. An unrelated archive read failure could stop the scheduler. The [regression cases](../tests/test_monitoring.py) reproduce these conditions. Status now reads cached samples, restores overlap from committed intervals, exposes the original verdict and action per attempt and verifies offline archives away from the inference loop.

The second review found that a crash between receipt publication and snapshot replacement could count a recovered attempt twice in timing history. The third pass confirmed the correction with 176 focused tests and a separate comparison against 500 simulated overlap cases. A final lookup check covers an unreadable earlier archive, mandatory verification of the selected job and a failed search when an archive is unreadable.

Loopback checks switched a healthy provider to malformed responses. Metrics became stale without an incident or a retry. A separate command-line watcher received successive JSON snapshots and disconnected without interrupting the job. Upgrade checks resumed paused runs from 0.1.1 and 0.4.2 with both grades verified.

All 763 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The ARM64 emulator passed 105 focused tests and a subsequent archive recheck that included both added index tests. Discovery verifies the status file checksum even for a negative match. Ruff, mypy, source distribution, installed wheel, loopback measurement, reuse, profile export and guide checks passed.
