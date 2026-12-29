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

## Remote workers 0.5.1

Three independent review passes covered worker placement, durable assignment and cleanup, operator controls, progress and transfer. The [worker tests](../tests/test_remote.py) and [fault injections](../tests/test_remote_review.py) check delayed commands after a graceful pause, a lost reply during `--wait`, stale resource samples, a replacement worker, policy changes, a failed journal sync and recovery during immediate pause. They also cover a grade arriving after its worker configuration changed and an older success delivered after a later outage.

A second review found that reordering mapping keys could invalidate a legitimate multi-phase reservation. An isolated run reproduced the rejection in both Harbor jobs. It also exposed competition between incoming evidence and local starts, including when staging and archive are separate filesystems. The closing review passed 197 focused tests plus independent probes. The worker now retires attempts only after confirming deletion, including on slow filesystems.

A separate SSH test used two isolated Debian guests, one x86-64 and one emulated ARM64, with a macOS coordinator. Both workers handled text jobs. Only the x86-64 worker ran the architecture-specific verifier. Two plans on distinct synthetic endpoints had six attempts in flight at forced scheduler termination. Restarting from the installed wheel recovered all six. Their two archives contained 48 valid grades in 60 unique attempts with 12 simulated outages. No production service or benchmark queue was used.

The final native SSH run used an installed wheel on the coordinator and isolated releases of Harbor and EvalScope on x86-64 Linux. The worker ran an invented GPQA item, a model-driven Harbor task against a loopback model and a Harbor reference solution. All three grades and 478 files verified centrally. No pending worker entries or trial containers remained. A separate upgrade check resumed a paused 0.5.0 plan and verified its old and new grades.

All 843 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The ARM64 emulator passed 151 focused tests. Ruff, mypy, source distribution, wheel, loopback measurement, reuse, profile export and guide checks passed.

## Shared storage and initialization 0.5.2

An independent reviewer tested five staged revisions against the [storage requirements](../architecture/B-ESTABLISHED-BENCHMARKING.md#73-shared-datasets-and-image-retention). The [archive and initialization tests](../tests/test_retention.py), [Docker cases](../tests/test_image_retention.py) and [worker checks](../tests/test_remote_retention.py) include the defects reproduced during review. The final review passed all 39 selected checks on volume identity, upgrade and interrupted startup. It confirmed that a paused older plan remained paused after restoring a missing snapshot.

- A fresh worker now checks for an overlapping endpoint and suite before registration. A copied lock grants no authority over local Docker tags. Remote cleanup checks the original coordinator, registration, assignment and acknowledgment. Lost or replaced state, worker and archive volumes prevent destructive actions.
- Registry digests and local IDs share their reference checks. Missing runtime images cannot hide active dependencies of exports. Provider-owned tags stay unchanged on restore. Earlier base archives recover replay links and corpus references from verified native evidence.
- Set preflight protects unselected source directories and archives. Initialization checks the actual cache volume as well as staging and Docker storage. Interrupted deletion resumes through an explicit action.

An isolated Debian guest initialized two synthetic releases using unmodified Harbor and EvalScope. A stopped container blocked removal of a test image. After container cleanup, one verified export restored the exact original ID and build tag. Removing the export left the runtime image intact. Initialization detected a missing dataset and restored the same bytes. In a separate SSH exercise the coordinator identified the three remote inputs used by an earlier 478-file archive. A new worker registered before its first job, refused live removal and retired one selected test file after shutdown. The 0.5.1 upgrade test retained both grades across a pause and restart.

All 917 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The ARM64 emulator passed 208 focused tests. Ruff, mypy, source distribution, installed wheel, loopback measurement, reuse, profile export and guide checks passed.

## Offline base comparison and evaluation 0.6.0

Independent review exercised three snapshots, with extra synthetic archives and independent arithmetic checks. The review found and the implementation corrected several ways a comparison could give misleading results.

- Missing candidate probes now preserve every baseline stream, slot, layout, prefix, insertion position and metric denominator. Valid answers survive unavailable concurrency evidence. Capacity requires evidence of the full output reservation even when the prompt also serves as a lookup.
- Both concurrent and isolated observations must qualify for calibration. A changed server fingerprint cannot inflate a tolerance. A changed cache state excludes that repeat and records the reason.
- Comparisons preserve tool argument types and the original source times for reused observations. Per-stream vision timings, actual work, cached lengths and timing sources prevent incompatible speed claims.
- Exact fractions preserve decisions at threshold boundaries. The reviewer independently checked 17,575 relative-loss decisions and 100 percentile calculations. The CLI schema covers all six exit codes, including malformed input.

The same portable 0.5.2 archives produced the same comparison checksum on macOS, x86-64 Debian and ARM64 Debian under emulation. The injected change after a peer exited was confined to slot 2, step 2. First choices stayed identical. Separate tests exercised a complete passing implementation policy without GPQA, a missing calibration, shorter grids, unavailable probabilities and two offline decisions after removing the synthetic source directories. The installed wheel passed its loopback measurement, export and reuse checks. A plan paused by 0.5.2 resumed with both grades verified.

All 998 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The ARM64 emulator passed 80 focused tests and the additional cache exclusion regression. Ruff, mypy, source distribution, wheel, schema and guide checks passed.

## Benchmark reporting and comparison 0.6.1

The independent review covered three snapshots of [scoring](../tests/test_benchmark_report.py), [comparisons](../tests/test_benchmark_comparison.py) and [boundary cases](../tests/test_benchmark_review.py). The final pass reran 86 focused tests and 36 independent probes. Another 900 combinations of contexts, grades, cancellations and repetitions agreed on eligibility.

- The report retains verified items across incomplete retries. A complete native result has precedence. Conflicts and missing attempts remain visible. Cancellation before dispatch can no longer make required observations appear optional.
- The comparator checks effective sampling and tool definitions, metric identity, task clocks and mandatory repetitions. It separates mixed conditions and unequal question weights. The combined mean uses underlying grades when a provider rounds each subset. Exact prices and durations avoid premature rounding.
- Exported grades omit arbitrary framework metadata. The archive keeps the original evidence. Unknown external dependencies and scale conflicts remain explicit.

An isolated Linux guest read 26 older synthetic runs with 46 benchmark sections. Thirty-two sections had native scores and fourteen had missing evidence or a restricted selection. The checks included five GPQA runs, tool use, image questions, SciCode-Verified, LOCA, Harbor verifier grades, clock limits and interruptions. LOCA tasks with different sandbox settings stayed separate. A 0.6.0 plan resumed after its first grade and verified both results.

A fresh EvalScope run against a synthetic loopback model matched one invented GPQA question in four older reference runs. It produced six pairwise reference checks and four candidate checks. Separate portable archives of ten invented questions produced 60 reference pairs and 40 candidate comparisons. One candidate passed and another failed. The archive with partial coverage reproduced the documented 27 of 38 and the 71.25% mean over four repetitions. macOS, x86-64 Linux and emulated ARM64 Linux produced identical report, comparison and evaluation checksums after fixing the summation of elapsed time across Python versions.

All 1,085 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The ARM64 emulator passed 86 focused tests. Ruff, mypy, source distribution, installed wheel, loopback measurement, reuse, profile export, schemas and guide checks passed.

## Historical evidence and cross-run queries 0.6.2

An independent reviewer tested the [three historical imports](../tests/test_legacy.py) and [offline selections](../tests/test_query.py), including renamed source archives in both orders. The recheck cleared all findings. It covered the 75 direct tests, 116 related reporting and comparison tests, 79 base cases against request records, five interrupted or retried synthetic batches, eight timing combinations and 414 filter cases.

- The reader indexes supplied archive directories by verified manifest ID. Reuse across renamed copies resolves in either order. The original observation counts once.
- Groups disclose mixed historical trials, control versions, timing, input sizes, budgets and server fingerprints. The base records show actual sampling parameters and distinguish fixed workloads from forced continuations. Unanswered questions in an interrupted native batch have no inherited sampling controls. Conflicting retries have no selected attempt.
- Historical run IDs can embed a routing label. The import now correlates step and request files by digest. It keeps missing metadata separate from zero and every imported row outside grading and reuse.

The same portable inputs yielded an identical selection checksum on macOS, x86-64 Debian and ARM64 Debian under emulation, with 267 rows, four groups, 264 distinct usable observations and six complete scored sections. An isolated x86-64 guest also read 27 older synthetic runs with 57 items across 12 benchmark names. The installed wheel passed its loopback and offline checks. The upgraded scheduler resumed a paused 0.6.1 plan and verified both grades.

All 1,160 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The ARM64 emulator passed 79 focused tests. Ruff, mypy, source distribution, installed wheel, all 34 schemas and documentation checks passed.

## Offline visual reports 0.6.3

An independent reviewer tested the [HTML renderer](visualization.md) against the original sealed records. The review found that descriptive comparisons could hide observed values and that partially covered points could mislabel missing observations. The display now distinguishes mixed reasons using the per-metric samples. It preserves top-token differences, residual mass and calibration evidence. Jobs without attempts show planned conditions. Prices are estimates with the recorded sources and currency. The reviewer rechecked partial and empty sets, including 1/3, 0/2 and 2/6 coverage, and absolute and relative cost thresholds.

A case-insensitive filesystem allowed alternate capitalization to bypass the output guard. A shared path check now protects archives, state and caches for initialization, derived JSON, HTML, corpus generation and profile exports. The reviewer independently checked 30 rejected writes through five interfaces and an allowed neighboring directory. All 58 [display](../tests/test_render.py) and [output](../tests/test_managed.py) tests passed in the independent review.

The [offline browser check](../tests/browser_report_check.py) exercised 12 synthetic reports in Chromium on Debian, including older observations, partial results and hostile labels. Each passed at desktop and mobile widths and with scripting disabled. The checks include keyboard access, local evidence links, filters, print controls, layout and network isolation. The installed macOS wheel and both Linux architectures emitted identical HTML bytes for both shipped examples.

All 1,218 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The ARM64 emulator passed 58 focused tests. Ruff, mypy, source distribution, wheel, example plans, loopback HTTP and documentation checks passed. A paused 0.6.2 plan resumed with both grades verified.

## Independent installations and combined deployment 0.7.0

The independent review found a malformed tokenizer could stop unrelated work and a lost tokenizer file could put a remote worker into recovery. Readiness now checks the declared digest, parser, vocabulary, token IDs and encode/decode operations on the same bytes. Each launch checks the file again. A late change leaves that measurement ungraded. Runtime inventory marks damaged optional package versions as unknown. The final review passed 206 selected tests, 12 additional damaged-metadata cases and a concurrent removal test. The unaffected job retained a valid zero. Both archives verified.

Initialization checks the scheduler, application and actual interpreter environments, including directory aliases. Separate virtual environments can share one Python executable. The set preflight checks selected helpers and destinations. New and repaired datasets check the actual hash directory. The reviewer reproduced the original path failures using real directory permissions and confirmed that read-only inspection still works.

We installed the built wheel in six pip configurations on macOS and four uv configurations on each Linux architecture. In the isolated x86-64 guest, a minimal installation ran a synthetic GPQA task through unmodified EvalScope. A Harbor worker ran two synthetic tasks with a reference solution and a model agent. A combined deployment ran A and B on different loopback endpoints under one scheduler. Their execution intervals overlapped. All 25 base cases completed, all three native grades were present, and both archives verified across 119 and 478 files. The partial Harbor selection remained clearly marked in reports.

All 1,285 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The ARM64 emulator passed 174 focused tests. Ruff, mypy, source distribution, wheel, schemas and documentation checks passed. The scheduler resumed a paused 0.6.3 plan and verified both grades.

## Incremental qualification 0.7.1

The [capacity review](measurements.md#reviewed-capacity-for-an-incremental-build) went through four independent checks. The reviewer reproduced unsafe acceptance after mixed server fingerprints, an altered input and output split, missing source evidence, serialized timings and explicit capacity rejections outside discovery. The corrections also cover replay order, remote dispatch, stale profiles and contradictory evidence in earlier sealed archives. All four disqualifying uncertainties prevent prior verification, export and policy credit. The [regressions](../tests/test_capacity_review.py) use fictional engineering statements and synthetic endpoints.

The installed wheel ran a baseline, its repeat and four candidates. Each full run made 176 requests for 83 cases. The matching change passed. A change to probabilities on one slot after a peer left failed the calibrated policy even though first choices matched. A changed workspace requirement forced direct checks. Selecting only the longest single stream for the retrieval sweep saved four requests and produced an inconclusive decision for the omitted baseline point. All four decisions and HTML reports were produced with the endpoints offline. No task benchmark was submitted.

Reanalyzing an older 0.5.2 archive on all three platforms yielded the same comparison checksum. All 1,383 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The ARM64 emulator passed 39 focused qualification tests and five further checks of prior evidence and replay. Ruff, mypy, source distribution, wheel, schemas and documentation checks passed. The scheduler resumed a paused 0.7.0 plan and verified both grades.

## Timed jobs and archive transactions 0.7.2

An independent reviewer reproduced delayed live status reads, dispatch deadlines consumed by the local scheduler lock and a pause reported as committed after a failed state write. The [transaction tests](../tests/test_catalog_transactions.py) cover these cases, cancellation during a durable write, loss of a previously empty archive mount, worker shutdown, stale CPU readings and concurrent changes to the worker’s tokenizer. The scheduler checks all reuse sources against the sealed evidence. A disposable index avoids reopening unrelated evidence after startup. Resource checks bracket the worker’s durable assignment.

The reviewer injected 130 ms writes during capacity discovery and unsupported case collection. A 5 ms event loop heartbeat had a maximum gap of 6 ms after the fix. Repeated cancellations preserved the exact archived file set through preparation, input writing, response collection and final sealing. Both completion orders of a tokenizer preflight and a monitor poll preserved the latest diagnosis and host sample age. An unrelated B task retained its valid zero.

On one macOS host we ran two previews and three submissions against six synthetic historical runs with 3,179 files totaling 12,313,028 bytes. With 0.7.1 each operation reverified all six unrelated runs at least once. After startup, none of the five operations reopened the unrelated native evidence on 0.7.2. The largest observed 5 ms heartbeat gap fell from 964 ms to about 7 ms in this experiment. This measures responsiveness during archive operations. It does not measure model speed.

An installed macOS wheel submitted three synthetic tasks over SSH to an isolated Linux worker. Unmodified EvalScope and Harbor returned three valid grades, the archive verified across 478 files, and no trial containers or outstanding worker attempts remained. With the mock endpoint shut down, another submission reused all three grades and the global CSV still contained three original rows. A paused 0.7.1 plan resumed with both grades verified.

All 1,433 tests passed on Python 3.11 and 3.14 on macOS and Python 3.13 on x86-64 Debian. The ARM64 emulator passed 156 selected tests. Ruff, mypy, source distribution, wheel, schemas and documentation checks passed.

## Worker resource accounting 0.7.3

Four independent passes reviewed [measurement and admission](resources.md) against the benchmark resource, storage and monitoring requirements. The [worker regressions](../tests/test_native_accounting.py) reproduce simultaneous CPU bursts split at a verifier boundary and at early container startup. Two 2-vCPU services originally led to reservations below 2.8 vCPUs. The repaired cases reserve 5.35 and 5.2 vCPUs respectively, including the first case's additional API allowance.

The reviewer measured three further failure modes. A second cancellation during client shutdown lost a policy error and produced a false zero. A delayed CPU read credited 1 vCPU for one third of a CPU of work. A private file appearing and disappearing between host samples yielded 8 MiB of unwarranted disk credit. The [teardown tests](../tests/test_native_execution.py) preserve the ungraded verdict. The corrected accounting uses the full CPU interval, matches stable files across the host reading and checks current RAM against the supervisor sample. A steady 8 MiB file still earns its credit. The last review passed 276 selected checks and 11 independent probes.

Journal replay now bounds memory for normal records and torn tails. A 14,000-row independent check used about 53 KB of Python allocations while reading. The 8 MiB torn tail used under 300 KB. Sparse or inconsistent measurements cannot justify a lower reservation. The archive preserves explicit gaps alongside a verified native zero and rejects a rewritten resource table even after its file digest is refreshed.

The installed wheel coordinated three synthetic Harbor and EvalScope jobs over SSH to a Linux worker. It verified 493 archived files, including 401 timed readings, and reused all three grades with the mock model stopped. A paused 0.7.2 plan resumed with both grades verified. Earlier published archives passed reconstruction of their original resource columns.

A separate isolated Linux run verified seven grades, including one zero, and 1,120 files. Its 1,089 timed readings covered containers, process trees, trial files and writable layers. Fourteen gaps remained explicit. All 1,516 tests passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. The ARM64 emulator passed 230 focused tests. Ruff, mypy, documentation, schemas, the source distribution and the installed wheel passed.

## Verifier dependencies 0.8.0

Two independent reviews checked the [frozen wheel repository](mirrors.md) against the benchmark environment, grading and recovery rules. The first reviewer reproduced an installation failure with a complete pip report, a read error that could discard a verified zero, an unreadable wheel directory under a restrictive file creation mask and late discovery of a conflicting image setting. The [regression tests](../tests/test_mirror.py) cover all four.

A trusted local verifier now publishes its receipt only after pip succeeds. The worker checks the effective service environment before running the agent and again at the actual Docker boundary. The inner read-only package directory stays accessible to the verifier under `umask 077` while its parents remain private. Temporary read failures leave the reservation and evidence available for recovery. The second reviewer ran 268 selected tests and 45 independent checks. All 16 injected read failures recovered the exact original zero or one and passed offline verification. A separate local check with pip 26.2.2 kept the receipt empty on installation failure.

The isolated x86-64 Linux worker used unmodified Harbor 0.31.0 and pip 25.0.1. An agent with public access and a separate offline verifier completed two clean repetitions scoring one. Changing the bytes of a transitive package at the same name and version changed the grade to zero. The comparator identified the incompatible grading dependencies. A separate non-root container with read-only root storage installed both checked wheels with the network disabled. Initialization rejected a missing file, an unresolved transitive requirement and a changed digest without changing local images.

The failure test deliberately supplied a wheel that pip could resolve but could not install. The incomplete operation left a full preliminary report and the test harness emitted a raw zero. In another trial the installer succeeded, the harness emitted one, and its receipt was missing. Both native rewards stayed on disk and neither entered the score. A minimal macOS installation verified all four Linux archives, including 1,098 files across five trials, and reproduced the Linux comparison byte for byte without the original host, Docker, the package parser or Harbor.

The complete 1,640 tests passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. On emulated ARM64 Linux, 430 selected tests passed. All six pip installation combinations, Ruff, mypy, schemas, guide checks, source distribution and installed wheel passed. A paused 0.7.3 plan resumed with both grades verified, and prior base and benchmark archives reproduced the expected decisions.

## Individual results 0.8.1

Four independent reviews checked [item and attempt storage](storage.md) against the archive, reporting and reuse requirements. The [regressions](../tests/test_item_results.py) cover disagreements between component scores, repeated measurements, incomplete native evidence, cancellation after an earlier failure and selections that never started. A disputed component no longer hides an agreed overall grade. An operator cancellation leaves the earlier attempt and its actual cause intact.

The last review rebuilt 153 synthetic archives from ten versions. The scheduler and the standalone rebuild returned identical catalogs of 765 rows. All 682 original items matched their offline reports. The reviewer also verified 321 pointers to status records for work that never started.

The separate Linux integration check used unmodified EvalScope 1.16.0 with eight synthetic questions. Two answers passed and six received valid zeros. The native and offline scores both came to 0.25. Reusing the result kept all eight references without another model call. On macOS, the installed wheel reconstructed a mixed collection of 68 archives, including the Linux results and earlier releases. All 124 original item grades matched the corresponding reports. Cold, warm and rebuilt catalogs agreed on all 170 rows.

All 1,701 tests passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. The ARM64 emulator passed 418 selected tests and 217 focused checks after the final pointer change. The installed wheel, source distribution, Ruff, mypy, schemas and documentation passed. The upgrade from 0.8.0 retained both grades including zero.

## Integrated base analysis 0.8.2

Three independent reviews followed the measurement from the submitted profile through the actual request, the archived evidence, reuse and the offline decision. The [integration tests](../tests/test_integrated_base.py) cover hosted APIs with limited telemetry, token boundaries, different renderers and server identities, client overlap and ambiguous byte fragments. Independent fixed answers remain available when a server cannot demonstrate capacity. Parallel measurements need evidence of overlap. An ambiguous prefill position or different server cannot widen a baseline's numerical tolerance.

The last review also checked 22 request accounting cases and eight renderer comparisons. In a separate replay of a 0.8.1 archive, four valid fixed answers remained usable, four ambiguous prefill observations were excluded and the numerical decision became inconclusive. The archived bytes remained unchanged.

Six installed-wheel runs on synthetic HTTP services confirmed the matching case, detected drift confined to the second slot after a peer finished, fell back to measurement on a changed deployment and reported incomplete coverage when a required position was missing. Older portable archives from 0.5.2 gave identical decisions on macOS and both Linux architectures.

All 1,731 tests passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. The ARM64 emulator passed 196 selected tests and 167 on the final revision. Ruff, mypy, schemas, documentation, the source distribution and the installed wheel passed. A paused plan from 0.8.1 resumed with its original grades.

## Integrated benchmark grading and recovery 0.8.3

Six independent reviews traced benchmark outcomes through request capture, official scoring, restart, reuse, calibration and offline reporting. The [grading tests](../tests/test_grading_integrity.py) cover unreadable evidence, interrupted streams, contradictory finish reasons, unexplained truncation, scores outside the declared scale and the distinction between an oracle run and an endpoint response. A fractional scorer with only zeroes and ones in a sample still uses its native scale. An unreadable file keeps the attempt pending for recovery.

On upgrade, a newly identified bad response invalidates the aggregate and its reuse. Attributable sibling items remain available. Recovery revisits any affected incident or resource estimate, including a paused plan and a reservation that previously required approval. The original archived files and their checksums stay unchanged. The final replay of the reviewer's upgrade, interruption and admission cases passed 122 checks, with four inapplicable cases skipped. The rebuilt catalogs from 68 older archives matched all 124 original item grades in their offline reports.

All 1,812 tests passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. The ARM64 emulator passed 158 selected tests on the final revision. The installed wheel passed a combined local run with synthetic inputs, Harbor and EvalScope on isolated Debian. Ruff, mypy, schema and guide checks, source and wheel packaging and restart of a paused 0.8.2 plan passed.

## Benchmark deadlines and scheduler isolation 0.8.4

Six independent passes covered effective framework clocks, plan identities, prompt counting, reporting and recovery. The [deadline tests](../tests/test_deadlines.py) include the top-level and generation timeout settings, review timeouts, exclusive dispatch for timed tasks with unknown model share, architecture aliases, selected task budgets, published revisions and requested versus effective parallelism. A plan with a client-only timeout cannot satisfy a new deadline that also includes prompt counting.

A timed-out stream keeps safe packets, measured time and any usage that arrived. A client retry after a terminal fault is rejected before parsing. The original termination and usage survive. Valid LOCA retries for blank, length and error replies still work. Collection keeps the native verdict separate from the selected grade and identifies individual conflicting requests even with two different failures in the same batch. The last independent review passed 244 checks.

On isolated Debian, EvalScope 1.16.0 ran eight original synthetic questions with a 73-second deadline. All eight requests used the declared policy and remaining context. The native and offline scores agreed and a second submission reused all eight items. A controlled two-second timeout sent one model request. The earlier HTTP 409 response led to 14 rejected client retries. HTTP 422 reduced that to one. The final archive preserved the local timeout, measured model time, unknown token counts and a single ungraded attempt without a scheduler retry.

All 1,876 tests passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. The ARM64 emulator passed 234 selected tests. Ruff, mypy, source and wheel packaging, installed CLI checks, documentation and schemas passed. A paused plan from 0.8.3 resumed and retained its original grades.

## Native recovery and interrupted trials 0.8.5

The independent review covered process ownership, pause and cancellation, unplanned shutdowns, missing native results, request evidence and temporary host failures. [Recovery tests](../tests/test_native_recovery.py) now exercise interruptions on both sides of the launch boundary. A durable stop takes priority. A temporary preparation error can qualify for a fresh attempt. Once execution begins, uncertain ownership, conflicting usage or an exhausted benchmark budget cannot authorize a fresh budget. The reviewer retested 37 independent reproductions and seven loopback HTTP failure cases, then checked initialization and the service examples.

In an isolated Debian VM, each control waited for a live Harbor container. Immediate pause preserved the interrupted attempt and stayed paused across restart. Resume produced one valid score of 1. Cancellation produced one ungraded attempt. Killing the scheduler and restarting it left a single infrastructure failure with no automatic Harbor retry. The respective archives verified 264, 114 and 107 files. No trial containers remained.

All 2,011 tests passed on macOS with Python 3.11 and 3.14 and on Debian x86-64 with Python 3.13. The ARM64 emulator passed 304 focused tests. On ARM a separate service example exposed a valid change of window after a solo retry. The deterministic demo now uses a fixed window and [a new regression](../tests/test_service.py) checks selective reuse at 16,384 and 65,536 tokens. All nine service tests then passed on all four targets. Extra process startup time was enabled only for the emulated test client. Ruff, mypy, source and wheel builds, installed CLI checks, documentation and schemas passed. A paused plan from 0.8.4 resumed with its original grades.
