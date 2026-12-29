"""Separate exact output agreement, format validity, and task correctness."""

from ..files import IntegrityError, Invalid, digest, loads
from .groups import Groups, Sample
from .model import Json
from .probes import Probe

EXACT = "deterministic_mismatch_rate"
ACCURACY = "functional_accuracy"
RETRIEVAL = "retrieval_accuracy"
CAPACITY = "verified_capacity"


def names(probe: Probe) -> list[str]:
    scene = probe.case.scenario
    if scene == "retrieval":
        return [CAPACITY, RETRIEVAL]
    if probe.case.family == "capacity":
        return [CAPACITY]
    return [
        EXACT,
        ACCURACY,
        *{
            "tools": ["valid_tool_call_rate", "tool_name_mismatch_rate", "argument_mismatch_rate"],
            "structured": ["valid_json_rate"],
            "vision": ["vision_accuracy"],
        }.get(scene, []),
    ]


def semantics(scene: str, details: Json) -> bool:
    answer = details["answer"]
    if scene == "tools":
        return bool(details["expected_arguments"] and details["valid_tool_call"])
    if answer["tool_calls"]:
        return False
    if scene == "structured":
        if not details["valid_json_object"]:
            return False
        obj = loads(answer["text"])
        return type(obj.get("count")) is int and obj["count"] == 3
    if scene not in {"vision", "text", "basic"}:
        raise Invalid("Unrecognized fixed-answer task")
    target = {"vision": "red", "text": "24", "basic": "ready"}[scene]
    return str(answer["text"]).strip().casefold() == target


def component(probe: Probe, key: str) -> list[str]:
    return [entry[key] for entry in probe.details["answer"]["tool_calls"]]


def answers(groups: Groups, left: Probe, right: Probe) -> None:
    scene = left.case.scenario
    expected = left.details["answer"]
    actual = right.details["answer"]

    def exact(a: object, b: object) -> Sample:
        if not (left.frozen and right.frozen):
            return Sample.gap("sampling_not_frozen", True)
        return Sample(value=float(a != b), method="exact")

    accuracy = Sample.paired(
        float(semantics(scene, left.details)), float(semantics(scene, right.details))
    )
    forms_a = left.details["argument_forms"]
    forms_b = right.details["argument_forms"]
    serializable = all(form == "string" for form in forms_a + forms_b)

    def exact_call(a: object, b: object) -> Sample:
        result = exact((forms_a, a), (forms_b, b))
        if not serializable and result.value == 0:
            return Sample.gap("serialized_arguments_unavailable", True)
        return result

    readings = {EXACT: exact_call(expected, actual), ACCURACY: accuracy}
    if scene == "tools":
        readings["valid_tool_call_rate"] = Sample.paired(
            float(left.details["valid_tool_call"]), float(right.details["valid_tool_call"])
        )
        readings["tool_name_mismatch_rate"] = exact(
            component(left, "name"), component(right, "name")
        )
        readings["argument_mismatch_rate"] = exact_call(
            component(left, "arguments"), component(right, "arguments")
        )
    elif scene == "structured":
        readings["valid_json_rate"] = Sample.paired(
            float(left.details["valid_json_object"]), float(right.details["valid_json_object"])
        )
    elif scene == "vision":
        readings["vision_accuracy"] = accuracy
    groups.add(
        left.scope,
        readings,
        [left.evidence, right.evidence],
        {
            "request_sha256": left.inputs,
            "baseline_answer": expected,
            "candidate_answer": actual,
            "text_equal": expected["text"] == actual["text"],
            "finish_equal": expected["finish"] == actual["finish"],
            "tool_calls_equal": (
                expected["tool_calls"] == actual["tool_calls"] and forms_a == forms_b
            )
            if serializable or expected["tool_calls"] != actual["tool_calls"] or forms_a != forms_b
            else None,
            "baseline_arguments": forms_a,
            "candidate_arguments": forms_b,
        },
    )


def record_index(probe: Probe) -> dict[str, Json]:
    """Match the actual stream, record identity, span, fraction, and expected value."""
    result = {}
    for item in probe.details.get("retrieval", []):
        key = digest({k: v for k, v in item.items() if k not in {"answer", "correct"}})
        if (
            key in result
            or type(item["correct"]) is not bool
            or item["correct"] != (item["answer"] == item["expected"])
        ):
            raise IntegrityError("Retrieval record is inconsistent")
        result[key] = item
    expected = {
        digest({**record, "stream": i})
        for i, records in enumerate(probe.case.records)
        for record in records
    }
    if expected != set(result) or len(result) != sum(map(len, probe.case.records)):
        raise IntegrityError("Mismatch between requested and scored retrieval records")
    return result


def coordinates(probe: Probe, record: Json) -> Json:
    return {
        **probe.scope,
        **{k: record[k] for k in ("stream", "position", "end", "fraction", "label")},
    }


def lookup(groups: Groups, left: Probe, right: Probe) -> None:
    sources = [left.evidence, right.evidence]
    if not left.verified:
        verification = Sample.gap(left.capacity.reason if left.capacity else left.reason)
    elif right.finding.verdict == "capacity_failure":
        verification = Sample.paired(1.0, 0.0, "verified_request")
    elif not right.verified:
        verification = Sample.gap(right.capacity.reason if right.capacity else right.reason)
    else:
        verification = Sample.paired(1.0, 1.0, "verified_request")
    groups.add(
        left.scope,
        {CAPACITY: verification},
        sources,
        {"request_sha256": left.inputs, "candidate_verdict": right.finding.verdict},
    )
    references = record_index(left)
    observations = record_index(right) if right.ok else {}
    for key, record in references.items():
        coords = coordinates(left, record)
        candidate = observations.get(key)
        if candidate is None:
            groups.gap(coords, [RETRIEVAL], right.reason, sources, side="candidate")
            continue
        groups.add(
            coords,
            {RETRIEVAL: Sample.paired(float(record["correct"]), float(candidate["correct"]))},
            sources,
            {
                "request_sha256": left.inputs,
                "expected": record["expected"],
                "baseline_answer": record["answer"],
                "candidate_answer": candidate["answer"],
            },
        )
