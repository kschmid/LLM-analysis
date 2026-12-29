# Shared storage and retention

Run `llm-analysis --root local storage` for a read-only JSON inventory. It verifies the plan snapshot, archived evidence, dataset checksums and any saved image exports. The check can take time on large archives. It needs no model access. The scheduler retains measurements and native evidence indefinitely. Completion and restart clean up disposable trial resources only.

## Initialize a set

Put an [initialization set](../examples/init-set.yaml) next to the private [benchmark recipes](initialization.md) on the intended worker. Each entry names a recipe and an immutable JSON lock path relative to the set. Use names meaningful to the installation. Set preflight reads every declared recipe, even with `--only`, so no selected output can alter another dataset or a managed archive. Keep datasets separate from the storage root and output files.

```sh
llm-analysis --root local init-set init-set.yaml
llm-analysis --root local init-set init-set.yaml --apply
llm-analysis --root local init-set init-set.yaml --only gpqa --apply
```

Repeat `--only` to select multiple names. A first preview can list unresolved image sizes. Each release is verified and committed independently. After a later entry fails, correct the problem and repeat. Existing locks are checked and missing assets repaired by the same rules as `init`. Use a new output for a changed release. Provide the same `--storage` and `--resources` policy files used for single-recipe initialization if they differ from the defaults.

Applied initialization records a copy of the sealed lock in `.llm-analysis-locks` at the worker root. Repeat `init --apply` with existing locks on older installations to populate that registry. Keep the original locks for use in the installation. Docker still owns its layer store. The registry contains no image layers.

## Check one action

For a removal, inspect the references and projected space first. Every command below previews one action. Supply the full ID from the inventory. Dataset IDs are bare SHA-256 values. Image IDs include `sha256:`.

```sh
llm-analysis --root local storage --remove-run "$RUN"
llm-analysis --root local storage --remove-dataset "$DATASET"
llm-analysis --root local storage --remove-image "$IMAGE"
llm-analysis --root local storage --preserve-image "$IMAGE"
llm-analysis --root local storage --restore-image "$IMAGE"
llm-analysis --root local storage --remove-export "$IMAGE"
```

Add `--apply` to the selected command only when ready. Pause and drain plans and shut down the scheduler first. Applied actions take the same exclusive locks as the scheduler and the initializer, re-read references and recheck identities. Paused and unfinished plans keep their assets. For older measurement plans with incomplete input references, finish or cancel those plans before deleting possible inputs. A reused run, a replay or a configured replay source can keep a source archive in use. Storage commands need no access to the replay archive or endpoint profiles to read the installation settings. Remove dependent archives first if their results are no longer needed.

The first scheduler or worker startup on this release binds the root to its role and stores matching identities on the state and archive or worker volumes. Keep `.llm-analysis-volumes.json` and the per-volume `.llm-analysis-volume.json` files during backup and restore. Missing or swapped volumes block startup and maintenance. During an upgrade, mount the original volumes before the first start. An older installation cannot establish these identities retroactively while its disks are absent. An initializer-only root needs no scheduler state.

The output includes active plan IDs, archive IDs, affected initialization digests, blockers and `applied`. Exit 0 means the check or operation succeeded, 1 indicates a blocker, 2 invalid input or a verification error and 3 a lock, identity or connection conflict. A preview with no blockers still has `applied: false`. Check the actual outcome after any interrupted operation.

### What changes

- **Archive** — verify the sealed files, record a retirement journal, move just the selected run aside, delete the verified contents and rebuild the catalog. An interrupted deletion appears in `pending_removals`. Inspect and repeat the same explicit command to finish. A changed or unexpected file stops deletion. Shared datasets, diagnostics, exports and other runs stay in place.
- **Dataset** — remove one verified snapshot or generated corpus. Archive verification and offline analysis still work. Replay can require reinitializing the exact content. A hard link outside the selected files reduces the expected recovery to zero for that file.
- **Runtime image** — remove only verified aliases created by the application's cache or build process. Other tags, upstream names and unrelated images stay in place. A running or stopped container referencing the image blocks removal. No force or global prune is used. Shared layers and build caches can leave actual recovery at zero. `images_before_layer_sharing` counts each known image ID once on this machine. A missing Docker service leaves availability unknown.
- **Selected preservation** — save one untagged image by exact ID in `.llm-analysis-images`. Check headroom before and during export, verify the configuration ID and checksum and reuse an existing verified export. Restore verifies the saved copy before loading and recreates only managed aliases. An upstream-only image is restored by ID without changing any provider tag. Review `unmanaged_aliases` and use the original initializer to verify or repair the release. Revalidate the release afterward. Deleting an export is separate from changing the runtime image. Interrupted export deletion appears in `pending_export_removals`.

Reported byte counts do not include unrelated files or filesystem metadata. `recoverable_bytes_upper_bound` allows for hard links and other tags. Filesystem snapshots, compression, shared layers and open file descriptors can reduce actual recovery. Volume readings can refer to the same device. Keep one managed installation per worker and Docker daemon so that its coordinator can see all plan references.

## Remote workers

Use the [coordinator installation](remote.md) and add `--worker WORKER_ID` for remote datasets, runtime images or exports. Run this from the same coordinator root. Stop the target worker service before applying a change. The first compatible connection from a running scheduler binds a fresh worker to that coordinator before work is accepted. A preview never binds a worker. The SSH maintenance command runs independently of the service and checks the code version, registered identity, local locks and any unfinished transfers. The coordinator supplies a fresh dependency summary, including paused plans. Direct deletion at a registered worker root is refused. Archives are always managed on the coordinator. Only local initialization authorizes removing Docker aliases. A copied lock provides references alone. Keep the original scheduler identity and originating workers reachable when retiring remote results so that the coordinator can verify the exact receipt and cleanup. An imported archive with an unrelated coordinator identity remains read-only for this command.
