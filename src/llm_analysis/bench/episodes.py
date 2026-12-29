"""Bind a native LOCA verdict to the seed, executed commands and every relay turn."""

import math
import re
import shlex
from datetime import datetime
from pathlib import Path

from ..files import Invalid, digest, loads
from ..files import read_evidence as read_json
from . import loca
from .attribution import message, wire_key
from .evalscope import BASE_URL, MODEL
from .evidence import matching, present
from .models import Unit


def command_evidence(root: Path, unit: Unit, config: dict) -> None:
    (state,) = read_json(root / "stopped.json")["containers"]
    if state["role"] != "agent/main" or state["oom"]:
        raise Invalid("No complete LOCA sandbox")
    runs: list[list[str]] = []
    executions: list[str] = []
    started: list[str] = []
    ended: list[str] = []
    for path in sorted(matching(root / "docker", "*.json")):
        row = read_json(path)
        route = row.get("path", "")
        if "command" in row:
            if (
                route != f"/containers/{state['id']}/exec"
                or row["role"] != "agent/main"
                or row["status"] != 201
                or row["method"] != "POST"
                or not row["exec_id"]
            ):
                raise Invalid("Unconfirmed LOCA command")
            executions.append(row["exec_id"])
            runs.append(row["command"])
        elif route.startswith("/exec/") and route.endswith("/start"):
            if row["status"] not in (101, 200) or row["method"] != "POST":
                raise Invalid("Incomplete LOCA command")
            started.append(route.removeprefix("/exec/").removesuffix("/start"))
        elif "execution" in row:
            result = row["execution"]
            if result["running"] is not False:
                continue
            if (
                route != f"/exec/{result['id']}/json"
                or row["status"] != 200
                or row["method"] != "GET"
                or result["container"] != state["id"]
                or type(result["exit"]) is not int
                or result["exit"] != 0
            ):
                raise Invalid("The agent command did not complete successfully")
            ended.append(result["id"])
    if len(set(executions)) != 4 or started != executions or ended != executions:
        raise Invalid("Incomplete LOCA command sequence")
    setup, run, verdict, history = runs
    first = shlex.split(command(setup, 60))
    base = f"output/tasks/{config['name']}/state0/"
    if (
        first[:2] != ["printf", "%s"]
        or loads(first[2]) != {"configurations": [config]}
        or first[3:] != ["|", "(", "cat", ">", "config.json", ")"]
        or shlex.split(command(verdict, 60)) != ["cat", base + "eval.json"]
        or shlex.split(command(history, 60)) != ["cat", base + "trajectory.json"]
    ):
        raise Invalid("Wrong LOCA configuration or verdict")
    if not runner_command(unit, run):
        raise Invalid("Unexpected ReAct parameters")


def command(cmd: list[str], deadline: int) -> str:
    if cmd[:-1] != ["timeout", "-s", "TERM", "-k", "5s", f"{float(deadline)}s", "bash", "-c"]:
        raise Invalid("Unexpected episode deadline")
    return cmd[-1]


def runner_command(unit: Unit, run: list[str]) -> bool:
    client = unit.native["settings"]["generation_config"]
    expected = [
        "loca",
        "run",
        "--strategy",
        "react",
        "--config-file",
        "config.json",
        "--output-dir",
        "output",
        "--model",
        MODEL,
        "--max-workers",
        "1",
        "--max-context-size",
        str(loca.CONTEXT),
        "--max-tool-uses",
        str(loca.BUDGET),
        "--max-tokens",
        "0",
        "--timeout",
        str(loca.SECONDS),
    ]
    if client.get("retries") is not None:
        expected.extend(["--max-retries", str(max(1, client["retries"]))])
    prefix = f"export LOCA_OPENAI_API_KEY=local-only; export LOCA_OPENAI_BASE_URL={BASE_URL}; "
    try:
        raw = command(run, unit.native["protocol"]["episode_seconds"])
        return raw.startswith(prefix) and shlex.split(raw[len(prefix) :]) == expected
    except (Invalid, ValueError):
        return False


def timed_out(root: Path, unit: Unit) -> bool:
    """The harness deadline is local policy. Require the exact command and timed exit."""
    try:
        (state,) = read_json(root / "stopped.json")["containers"]
        seconds = unit.native["protocol"]["episode_seconds"]
        token = None
        start = None
        for path in sorted(matching(root / "docker", "*.json")):
            row = read_json(path)
            cmd = row.get("command", [])
            if (
                cmd
                and runner_command(unit, cmd)
                and state["role"] == "agent/main"
                and state["oom"] is False
                and row["role"] == "agent/main"
                and row["status"] == 201
                and row["path"] == f"/containers/{state['id']}/exec"
                and row["method"] == "POST"
            ):
                if token:
                    return False
                token = row["exec_id"]
            elif (
                token
                and row["path"] == f"/exec/{token}/start"
                and row["status"] in (101, 200)
                and row["method"] == "POST"
            ):
                start = datetime.fromisoformat(row["at"])
            elif (
                start
                and row["path"] == f"/exec/{token}/json"
                and row["method"] == "GET"
                and row["status"] == 200
            ):
                status = row["execution"]
                if status["running"] is False:
                    elapsed = (datetime.fromisoformat(row["at"]) - start).total_seconds()
                    return bool(
                        status["id"] == token
                        and status["container"] == state["id"]
                        and (
                            (status["exit"] == 124 and elapsed + 0.25 >= seconds)
                            or (status["exit"] == 137 and elapsed + 0.25 >= seconds + 5)
                        )
                    )
    except (ValueError, TypeError, KeyError, AttributeError, Invalid):
        return False
    return False


def after_trim(prior: list[dict], event: dict) -> list[dict]:
    info = event["trim_info"]
    after = info["messages_after_trim_sample"]
    removed = len(prior) - len(after)
    if (
        event["context"] != "main_api_call"
        or not after
        or removed <= 0
        or info["original_message_count"] != len(prior)
        or info["trimmed_message_count"] != len(after)
        or info["removed_count"] != removed
        or info["max_context_size"] != loca.CONTEXT
        or info["available_context"] != loca.CONTEXT
        or info["max_tokens"] != 0
        or info["original_total_tokens"] <= loca.CONTEXT
        or not 0 <= info["trimmed_total_tokens"] <= loca.CONTEXT
        or after != [prior[0], *prior[removed + 1 :]]
        or (len(after) > 1 and after[1]["role"] != "assistant")
    ):
        raise Invalid("Unverifiable LOCA history trim")
    return after


def transport_failure(value: str) -> bool:
    # Restrict this check to upstream MCP transport/discovery diagnostics.
    # A bad path, bad argument or task error can be a genuine model mistake.
    return bool(
        re.match(
            r"^\[Tool execution (?:failed \(BlockingIOError\):|failed after all retry attempts\]|"
            r"(?:failed|error):\s*(?:Failed to connect\b|Unknown tool\b|Connection (?:closed|reset)\b|"
            r"\[Errno 11\]|\[Errno (?:32|104)\] (?:Broken pipe|Connection reset by peer)\b|"
            r"Broken pipe\b|write could not complete without blocking))",
            value,
            re.I,
        )
    )


def replay_turns(
    root: Path, config: dict, trajectory: dict, steps: int, max_attempts: int
) -> tuple[int, list[int]]:
    history = trajectory["conversation"]["full_messages_history"]
    payload = trajectory["provider_payload"]
    events = trajectory["events"]
    trims = {e["step"]: e for e in events["trim"]}
    calls = sorted(matching(root / "requests", "*.json"))
    if (
        trajectory.get("schema_version") != "loca_traj_v1"
        or trajectory["backend"] != "openai"
        or payload["model"] != MODEL
        or not steps <= len(calls) <= steps * max_attempts
        or len(payload["usage_tracking"]) != steps
        or len(trims) != len(events["trim"])
        or any(e for k, e in events.items() if k != "trim")
        or history[0]["role"] != "user"
        or not history[0]["content"]
    ):
        raise Invalid("Incomplete LOCA call journal")
    budget = loca.ToolBudget(config)
    prior = [history[0]]
    cursor = 1
    accepted: list[int] = []
    attempts = 0
    for call, path in enumerate(calls, 1):
        step = len(accepted) + 1
        attempts += 1
        if attempts > max_attempts or step > steps:
            raise Invalid("Unexpected LOCA retry")
        wire = read_json(path)
        wire_key(wire, episode=True)
        incoming = wire["incoming"]
        if step in trims:
            prior = after_trim(prior, trims.pop(step))
        budget.request(incoming)
        (packet,) = wire["response"]
        record: dict = {}
        sent = budget.deliver(packet, record)
        usage = payload["usage_tracking"][step - 1]
        if (
            wire["call"] != call
            or wire["timeout_seconds"] != loca.SECONDS
            or wire["path"] != "/v1/chat/completions"
            or incoming["model"] != MODEL
            or incoming["messages"] != prior
            or wire["parameters"]["messages"] != prior
            or wire["parameters"]["tools"] != incoming["tools"]
            or not sent
            or record["loca"] != wire["loca"]
            or packet["choices"][0]["finish_reason"] != wire["termination"]
            or packet["usage"]["prompt_tokens"] != wire["input_tokens"]
            or packet["usage"]["completion_tokens"] != wire["output_tokens"]
        ):
            raise Invalid("Unexpected LOCA wire evidence")
        if budget.pending:
            continue
        accepted.append(call)
        attempts = 0
        if (
            usage["step"] != step
            or usage["prompt_tokens"] != wire["input_tokens"]
            or usage["completion_tokens"] != wire["output_tokens"]
            or any(packet["usage"].get(k, 0) != v for k, v in usage.items() if k != "step")
        ):
            raise Invalid("LOCA transcript or tool policy drift")
        reply = sent["choices"][0]["message"]
        ids = []
        for tool in reply.get("tool_calls") or []:
            ids.append(tool["id"])
            if tool["function"].get("arguments", "") == "":
                tool["function"]["arguments"] = "{}"
        if reply != history[cursor]:
            raise Invalid("Unmatched assistant turn")
        cursor += 1
        prior.append(reply)
        if step < steps:
            results = history[cursor : cursor + len(ids)]
            if (
                not ids
                or any(item["role"] != "tool" for item in results)
                or sorted(item["tool_call_id"] for item in results) != sorted(ids)
            ):
                raise Invalid("Missing native tool results")
            executable = {v["id"] for v in reply["tool_calls"] if budget.counted(v)}
            if any(
                item["tool_call_id"] in executable and transport_failure(item["content"])
                for item in results
            ):
                raise Invalid("Native MCP service lost a declared tool or its connection")
            prior.extend(results)
            cursor += len(ids)
        elif ids and (
            record["loca"]["before"] >= loca.BUDGET
            or not any(budget.claimed(v) for v in reply["tool_calls"])
        ):
            raise Invalid("No final response or completion claim")
    if (
        trims
        or budget.pending
        or len(accepted) != steps
        or cursor != len(history)
        or prior != trajectory["conversation"]["messages"]
        or prior != trajectory["messages"]
    ):
        raise Invalid("Unexpected terminal LOCA history")
    return budget.used, accepted


class Episodes:
    def __init__(self, root: Path, unit: Unit, *, partial: bool = False):
        # A partial report can only contribute a fully attributable episode.
        self.root = root
        self.unit = unit
        self.tools = 0

    def verify(
        self, subset: str, index: int, identity: str, row: dict, prediction: dict
    ) -> list[int]:
        root = self.root
        config = loca.configuration(self.unit)
        folder = root / "episode"
        launch = read_json(root / "launch.json")["binding"]["samples"]
        (frozen,) = launch[subset]
        metadata = {"configuration": config, "seed": config["env_params"]["seed"]}
        if (
            set(launch) != {subset}
            or subset != config["name"]
            or index != 0
            or frozen["id"] != str(row["index"])
            or frozen["identity"] != identity
            or frozen["metadata"] != digest(metadata)
            or read_json(folder / "config.json") != {"configurations": [config]}
        ):
            raise Invalid("Unconfirmed episode identity")
        command_evidence(root, self.unit, config)
        log = folder / "env.log"
        # Upstream can still write status=success and a zero when the input
        # generator returned early. Missing submissions after setup are normal.
        if present(log):
            with log.open(errors="replace") as stream:
                if any(
                    re.search(
                        r" - (?:ERROR|WARNING) - (?:Preprocessing failed|Error (?:running|during) preprocessing|"
                        r"Could not import preprocessing module|Configuration generation failed|Error generating configuration)",
                        line,
                        re.I,
                    )
                    for line in stream
                ):
                    raise Invalid("LOCA task preparation failed")
        trajectory = read_json(folder / "trajectory.json")
        verdict = read_json(folder / "eval.json")
        results = read_json(folder / "results.json")
        if (
            read_json(folder / "config_react.json") != {"configurations": [config]}
            or read_json(folder / "task_mapping.json") != {subset: 0}
            or read_json(folder / "token_stats.json")["usage_tracking"]
            != trajectory["provider_payload"]["usage_tracking"]
            or read_json(folder / "all_trajectories.json") != {subset: {"state0": trajectory}}
        ):
            raise Invalid("Conflicting ReAct run evidence")
        proof = read_json(folder / "attribution.json")
        score = row["sample_score"]["score"]
        accuracy, steps = verdict["accuracy"], verdict["steps"]
        if (
            verdict["status"] != "success"
            or type(steps) is not int
            or steps < 1
            or type(accuracy) not in (int, float)
            or not 0 <= accuracy <= 1
            or trajectory["task"]
            != {
                "config_name": subset,
                "env_class": config["env_class"],
                "env_params": config["env_params"],
                "task_id": 0,
                "config_id": 0,
                "run_id": 0,
            }
            or trajectory["metrics"]["completed"] is not True
            or trajectory["metrics"]
            != {"accuracy": accuracy, "total_steps": steps, "completed": True}
            or score["main_score_name"] != "accuracy"
            or score["value"] != {"accuracy": accuracy, "steps": steps}
            or score["explanation"] != verdict["feedback"]
            or not isinstance(verdict["feedback"], str)
            or prediction["metadata"] != {**metadata, "evaluation": verdict}
            or prediction["metadata"] != row["sample_score"]["sample_metadata"]
        ):
            raise Invalid("Contradictory LOCA evidence")
        (choice,) = prediction["model_output"]["choices"]
        final = message(choice["message"]["content"])
        msgs = [{k: v for k, v in m.items() if k != "id"} for m in row["messages"]]
        if (
            choice["message"]["role"] != "assistant"
            or prediction["model_output"]["model"] != MODEL
            or score["prediction"] != final
            or score["extracted_prediction"] != final
            or proof
            != {
                "trajectory": digest(trajectory["conversation"]["full_messages_history"]),
                "messages": digest(msgs),
                "answer": digest(final),
            }
        ):
            raise Invalid("Episode reconstruction mismatch")
        max_attempts = max(1, self.unit.native["settings"]["generation_config"]["retries"])
        self.tools, accepted = replay_turns(root, config, trajectory, steps, max_attempts)
        self.retries = accepted[-1] - steps
        batch = results["summary"]
        per = results["per_config"][subset]
        if (
            results["metadata"]["model"] != MODEL
            or results["metadata"]["total_tasks"] != 1
            or set(results["per_config"]) != {subset}
            or (batch["total_success"], batch["total_error"], per["success"], per["error"])
            != (1, 0, 1, 0)
            or any(
                n["avg_accuracy"] != round(accuracy, 4)
                or n["avg_steps"] != steps
                or n["avg_tool_calls"] != self.tools
                for n in (batch, per)
            )
        ):
            raise Invalid("Episode and native summary disagree")
        return accepted

    def summary(self, metrics: list[dict], items: list[dict]) -> dict:
        (item,) = items
        (steps,) = [m for m in metrics if m["identity"]["name"] == "steps"]
        if (
            len(metrics) != 2
            or steps["identity"]["aggregation"] != "mean"
            or steps["num"] != 1
            or type(steps["score"]) not in (int, float)
            or not math.isclose(steps["score"], item["metrics"]["steps"], rel_tol=0, abs_tol=1e-10)
            or item["metric"] != "accuracy"
        ):
            raise Invalid("Missing or conflicting LOCA steps")
        return {
            "tool_calls": self.tools,
            "native_retries": self.retries,
            "steps": item["metrics"]["steps"],
            "episode": self.unit.task.id,
            "protocol": self.unit.native["protocol"],
        }
