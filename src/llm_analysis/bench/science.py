"""Import SciCode-Verified problems and scored steps, retaining the native OR grader."""

import base64
import hashlib
import math
import re
from collections import defaultdict, deque
from pathlib import Path

from ..files import Invalid, digest
from ..files import read_evidence as read_json
from .attribution import message, wire_key
from .evidence import matching, present
from .models import Unit


def verified_step(meta: dict, environments: list[str], seconds: int) -> bool:
    """A broken sandbox has no complete per-environment verdict, even if assigned 0."""
    result = meta["execution_result"]
    seen: dict[str, bool] = {}
    elapsed = {}
    output = str(result.get("output") or "") + str(result.get("error") or "")
    for line in output.splitlines():
        # Ignore the failed submission's stdout after the native summary.
        if line.startswith("--- last environment output"):
            break
        found = re.fullmatch(r"SCV_ENV (\S+) (PASS|FAIL) (\d+(?:\.\d+)?)s", line)
        if not found or found[1] in seen or any(seen.values()):
            raise Invalid("Unrecognized environment verdict")
        seen[found[1]] = found[2] == "PASS"
        elapsed[found[1]] = float(found[3])
    passed = any(seen.values())
    timed = [k for k, v in elapsed.items() if v >= seconds]
    if (
        not seen
        or list(seen) != environments[: len(seen)]
        or (not passed and len(seen) != len(environments))
        or result.get("status") != ("success" if passed else "error")
        or result.get("tool_name") != "python_executor"
        or meta.get("per_env") != seen
        or meta.get("grading_seconds") != elapsed
        or type(meta.get("grading_seconds_total")) not in (int, float)
        or meta.get("grading_seconds_total") != round(sum(elapsed.values()), 1)
        or meta.get("timed_out_envs") != timed
        or meta.get("timed_out") is not (not passed and bool(timed))
    ):
        raise Invalid("Unverified environment evidence")
    return passed


def executed(root: Path) -> list[str]:
    """Pair successful uploads and executions in the owned grader's Docker journal."""
    scripts: dict[str, str] = {}
    pending: dict[str, str] = {}
    checks = []
    commands: set[str] = set()
    starts: set[str] = set()
    for path in sorted(matching(root / "docker", "*.json")):
        row = read_json(path)
        if "script" in row:
            name = row["script"]["name"]
            if row["status"] != 200 or row["role"] != "verifier/main" or name in scripts:
                raise Invalid("Unconfirmed grading script upload")
            scripts[name] = row["script"]["sha256"]
        if row.get("scripts"):
            names = row["scripts"]
            if (
                row["role"] != "verifier/main"
                or len(names) != 1
                or row["status"] != 201
                or names[0] not in scripts
            ):
                raise Invalid("Unexpected grading script execution")
            if not row.get("exec_id") or row["exec_id"] in commands:
                raise Invalid("Reused grading command identity")
            commands.add(row["exec_id"])
            pending[row["exec_id"]] = scripts.pop(names[0])
        if row["path"].endswith("/start") and "/exec/" in row["path"]:
            key = row["path"].split("/")[-2]
            if key in starts:
                raise Invalid("Repeated grading start")
            starts.add(key)
            if key in pending and row["status"] in (200, 101):
                checks.append(pending.pop(key))
    if scripts or pending:
        raise Invalid("Incomplete grading commands")
    return checks


def script_hash(program: str, wrapper: str, step: dict) -> str:
    """Check the grader's recorded source binding without evaluating submitted code."""
    source = re.search(
        r"(?m)^_src = base64[.]b64decode[(]'([A-Za-z0-9+/=]+)'[)][.]decode[(][)]$", program
    )
    if (
        not source
        or digest(program[: source.start(1)] + "PAYLOAD" + program[source.end(1) :]) != wrapper
    ):
        raise Invalid("Unknown grading program")
    try:
        submitted = base64.b64decode(source[1], validate=True).decode()
    except ValueError as exc:
        raise Invalid("Malformed grader payload") from exc
    count = len(step["test_cases"])
    bindings = re.findall(r"(?m)^targets = process_hdf5_to_tuple[(]'([^']+)', (\d+)[)]$", submitted)
    if not count or bindings != [(step["step_number"], str(count))]:
        raise Invalid("Grading program refers to a different step or test count")
    return hashlib.sha256(program.encode()).hexdigest()


class Science:
    def __init__(self, root: Path, unit: Unit, *, partial: bool = False):
        self.root = root
        self.sandbox = unit.native["sandbox"]
        self.problem = unit.task.id
        if (
            unit.native.get("problems") != [self.problem]
            or sum(map(len, unit.samples.values())) != 1
        ):
            raise Invalid("One assigned problem per grading sandbox required")
        self.samples = read_json(root / "launch.json")["binding"]["samples"]
        self.wire: dict[str, deque[int]] = defaultdict(deque)
        if set(self.samples) != set(unit.samples):
            raise Invalid("Missing assigned problems")
        for i, path in enumerate(sorted(matching(root / "requests", "*.json")), 1):
            row = read_json(path)
            if row["call"] != i:
                raise Invalid("Ambiguous call sequence")
            if partial and (row.get("faults") or row.get("status") != 200):
                continue
            self.wire[wire_key(row)].append(i)

    def verify(
        self, subset: str, index: int, identity: str, row: dict, prediction: dict
    ) -> list[int]:
        frozen = self.samples[subset][index]
        meta = prediction["metadata"]
        sample = row["sample_score"]
        history = row["messages"]
        steps = [step["step_number"] for step in meta["sub_steps"]]
        selected = [k for k, step in enumerate(steps) if step not in self.sandbox["skipped"]]
        graded = [steps[k] for k in selected]
        choices = prediction["model_output"]["choices"]
        trace_file = (
            self.root / "results" / "attribution" / (digest([subset, str(row["index"])]) + ".json")
        )
        if not present(trace_file):
            raise Invalid("Missing cumulative prompt verification")
        trace = read_json(trace_file)
        if (
            not selected
            or meta["problem_id"] != self.problem
            or len(steps) != len(set(steps))
            or frozen["id"] != str(row["index"])
            or frozen["identity"] != identity
            or frozen["metadata"] != digest(meta)
            or meta != sample["sample_metadata"]
            or row.get("target") is not None
            or len(steps) * 2 != len(history)
            or len(choices) != 1
            or choices[0]["message"] != history[2 * selected[-1] + 1]
            or trace
            != {
                "wrapper": trace.get("wrapper"),
                "metadata": frozen["metadata"],
                "history": digest([[m["role"], message(m["content"])] for m in history]),
                "scored_steps": selected,
            }
        ):
            raise Invalid("Step identity or grading metadata changed")
        score = sample["score"]
        values = score["value"]
        if (
            score.get("prediction") != message(history[2 * selected[-1] + 1]["content"])
            or set(values) != {"main_problem", *graded}
            or set(score["metadata"]) != set(graded)
            or executed(self.root)
            != [
                script_hash(
                    score["metadata"][steps[k]]["executed_code"],
                    trace.get("wrapper", ""),
                    meta["sub_steps"][k],
                )
                for k in selected
            ]
        ):
            raise Invalid("Problem or step denominator changed")
        calls = []
        passed = []
        for k in selected:
            prompt, answer = history[2 * k : 2 * k + 2]
            if prompt["role"] != "user" or answer["role"] != "assistant":
                raise Invalid("Unexpected roles")
            expected = digest(
                [
                    digest([{"role": "user", "content": prompt["content"]}]),
                    message(answer["content"]),
                ]
            )
            if not self.wire[expected]:
                raise Invalid("Missing generated step")
            calls.append(self.wire[expected].popleft())
            step = steps[k]
            result = verified_step(
                score["metadata"][step],
                self.sandbox["environments"],
                self.sandbox["per_environment_seconds"],
            )
            if type(values[step]) not in (int, float) or values[step] != int(result):
                raise Invalid("Mismatched step verdict")
            passed.append(result)
        if (
            calls != sorted(calls)
            or type(values["main_problem"]) not in (int, float)
            or values["main_problem"] != int(all(passed))
        ):
            raise Invalid("Problem result or request order changed")
        return calls

    def summary(self, metrics: list[dict], items: list[dict]) -> dict:
        if any(self.wire.values()):
            raise Invalid("Unattributed step requests")
        by_name = {m["identity"]["name"]: m for m in metrics}
        if len(metrics) != 2 or set(by_name) != {"main_problem_pass_rate", "subproblem_pass_rate"}:
            raise Invalid("Missing native step report")
        main = [item["score"] for item in items]
        steps = [v for item in items for k, v in item["metrics"].items() if k != "main_problem"]
        for name, values in (("main_problem_pass_rate", main), ("subproblem_pass_rate", steps)):
            metric = by_name[name]
            expected = math.fsum(values) / len(values)
            if (
                metric["num"] != len(values)
                or metric["identity"] != {"name": name, "aggregation": "identity", "dimensions": {}}
                or type(metric["score"]) not in (int, float)
                or not any(
                    math.isclose(metric["score"], v, abs_tol=1e-10)
                    for v in (expected, round(expected, 4))
                )
                or (metric.get("num_correct") is not None and metric["num_correct"] != sum(values))
            ):
                raise Invalid("Conflicting problem or step aggregation")
        return {
            "subproblem_pass_rate": by_name["subproblem_pass_rate"]["score"],
            "subproblems": len(steps),
        }
