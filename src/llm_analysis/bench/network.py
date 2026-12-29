"""Verify the network topology resolved by the installed Harbor backend."""

import re
from pathlib import Path
from typing import Any

import httpx

from ..files import CoreError, Invalid, loads, read_json, regular, write_json
from .models import Unit
from .ownership import ROLE, object_info

PROJECT = "com.docker.compose.project"
EGRESS = "infrastructure/egress"


def policies(unit: Unit, domain: str) -> list[dict[str, Any]]:
    names = [domain]
    if (
        domain == "agent"
        and not unit.native.get("verifier_environment")
        and "verifier" in unit.network
    ):
        names.append("verifier")
    result: list[dict[str, Any]] = []
    for name in names:
        info = unit.network[name]
        for mode, hosts in (
            (info["setup"]["network_mode"], info["setup"].get("allowed_hosts") or []),
            (info["mode"], info.get("allowed_hosts") or []),
        ):
            row = {"mode": mode, "hosts": hosts}
            if not result or row != result[-1]:
                result.append(row)
    return result


def controlled(unit: Unit, domain: str) -> bool:
    return any(p["mode"] != "public" for p in policies(unit, domain))


def instruction(args: list[str]) -> dict:
    match args:
        case ["network-policy", "allow-all"]:
            return {"mode": "public", "hosts": []}
        case ["network-policy", "deny-all"]:
            return {"mode": "no-network", "hosts": []}
        case ["network-policy", "allow", *hosts] if hosts:
            return {"mode": "allowlist", "hosts": hosts}
        case _:
            raise Invalid("Unrecognized network transition")


def check(
    unit: Unit, owner: str, domain: str, role: str, item: dict, egress_id: str | None
) -> dict:
    project = item["Labels"][PROJECT]
    cfg = item["HostConfig"]
    mode = cfg.get("NetworkMode") or ""
    if not mode or mode in ("host", "none", "bridge", "default"):
        raise Invalid("Unverified network attachment")
    restricted = controlled(unit, domain)
    if restricted and role != EGRESS:
        if (
            not mode.startswith("container:")
            or "NET_RAW" not in (cfg.get("CapDrop") or [])
            or set(cfg.get("CapAdd") or []).intersection({"NET_RAW", "NET_ADMIN", "ALL"})
            or (item.get("NetworkingConfig") or {}).get("EndpointsConfig")
        ):
            raise Invalid("Restricted service must share only the verified egress controller")
        other = object_info("container", mode.split(":", 1)[1], owner)
        labels = other["Config"]["Labels"]
        if (
            labels.get(PROJECT) != project
            or labels.get(ROLE) != EGRESS
            or mode != "container:" + other["Id"]
            or other["Image"] != egress_id
        ):
            raise Invalid("Network controller identity does not match the restricted service")
        return {"role": role, "domain": domain, "attachment": other["Id"], "controlled": True}

    if mode.startswith("container:"):
        raise Invalid("Unexpected shared network namespace")
    network = object_info("network", mode, owner)
    endpoints = (item.get("NetworkingConfig") or {}).get("EndpointsConfig") or {}
    if (
        network["Labels"].get(PROJECT) != project
        or network.get("Internal")
        or network.get("Driver") != "bridge"
        or set(endpoints).difference({mode, network["Id"]})
    ):
        raise Invalid("Missing or unexpected project network")
    if restricted != (role == EGRESS):
        raise Invalid("Unexpected network control infrastructure")
    data: dict[str, Any] = {
        "role": role,
        "domain": domain,
        "controlled": restricted,
        "attachment": network["Id"],
    }
    if restricted:
        env = dict(e.split("=", 1) for e in item.get("Env") or [] if "=" in e)
        bound = {
            "mode": env.get("EGRESS_CONTROL_INITIAL_NETWORK_MODE"),
            "hosts": env.get("EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS", "").split(),
        }
        if bound != policies(unit, domain)[0] or "NET_ADMIN" not in (cfg.get("CapAdd") or []):
            raise Invalid("Network controller has a different startup policy")
        data["initial"] = bound
    return data


def complete(unit: Unit, bindings: list[dict], changes: list[dict]) -> bool:
    """Compare verified startup and successful network changes, in application order."""
    if "sandbox" in unit.native and "runner" in unit.network:
        domain = "agent" if "agent/main" in unit.images else "verifier"
        return bool(
            unit.network.get(domain, {}).get("mode") == "offline"
            and not changes
            and bindings == [{"domain": domain, "role": domain + "/main", "mode": "none"}]
        )
    if len(bindings) != len({(r["domain"], r["role"]) for r in bindings}):
        return False
    expected = {key for key in unit.images if not key.startswith("infrastructure/")}
    if expected != {row["role"] for row in bindings if row["role"] != EGRESS}:
        return False
    for domain in {key.split("/")[0] for key in expected}:
        controls = [r for r in bindings if r["domain"] == domain and r["role"] == EGRESS]
        if not controlled(unit, domain):
            if controls:
                return False
            continue
        if len(controls) != 1:
            return False
        actual = [controls[0]["initial"]]
        for change in changes:
            if change["domain"] == domain:
                if not change.get("verified"):
                    return False
                if change["policy"] != actual[-1]:
                    actual.append(change["policy"])
        need = policies(unit, domain)
        # Frameworks can restore the original baseline after an isolated phase.
        if actual[: len(need)] != need or any(p != need[0] for p in actual[len(need) :]):
            return False
    return True


def confirm(owner: str, change: dict) -> bool:
    """Check a completed controller exec while Docker still owns its record."""
    if change.get("verified"):
        return True
    try:
        path = change["path"]
        if (
            not re.fullmatch(r"/(?:v[0-9]+[.][0-9]+/)?exec/[a-f0-9]{64}/json", path)
            or path.split("/")[-2] != change["id"]
        ):
            return False
        obj = object_info("container", change["container"], owner)
        if obj["Id"] != change["container"] or obj["Config"]["Labels"][ROLE] != EGRESS:
            return False
        transport = httpx.HTTPTransport(uds="/var/run/docker.sock")
        with httpx.Client(transport=transport, base_url="http://docker", timeout=10) as client:
            response = client.get(path)
            status = loads(response.content)
        return bool(
            response.status_code == 200
            and status["ContainerID"] == obj["Id"]
            and status["Running"] is False
            and status["ExitCode"] == 0
        )
    except (httpx.HTTPError, CoreError, KeyError, ValueError, OSError, TypeError):
        return False


def retry(owner: str, native: Path) -> None:
    path = native / "network.json"
    if not regular(path):
        return
    record = read_json(path)
    changed = False
    for change in record["transitions"]:
        if not change.get("verified") and confirm(owner, change):
            change["verified"] = True
            changed = True
    if changed:
        write_json(path, record)
