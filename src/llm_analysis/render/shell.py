"""Static, offline HTML with local filtering. Dynamic values are always text."""

import base64
import hashlib
import html
import json
import math
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any

from .. import __version__

TONE = {
    "pass": "good",
    "correct": "good",
    "confirmed": "good",
    "improved": "good",
    "complete": "good",
    "warning": "warn",
    "partial": "warn",
    "partial_credit": "warn",
    "under_review": "warn",
    "pending": "warn",
    "failure": "bad",
    "incorrect": "bad",
    "counted_failure": "bad",
    "capacity_failure": "bad",
    "inconclusive": "quiet",
    "excluded_error": "quiet",
    "cancelled": "quiet",
    "historical_only": "quiet",
    "native_grade": "info",
    "descriptive": "info",
}


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def human(value: str) -> str:
    return value.replace("_", " ")


def text(value: object) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return str(value)


def compact(value: str, limit: int = 25) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 9] + "…" + value[-8:]


def number(value: int | float | None, unit: str = "", *, change: bool = False) -> str:
    """No small nonzero value is printed as zero. The details retain exact inputs."""
    if value is None:
        return "Unavailable"
    if unit in ("fraction", "relative"):
        v = 100 * value
        if not math.isfinite(v):
            return f"{value:g} {unit}"
        suffix = " pp" if change and unit == "fraction" else "%"
        if v and (abs(v) < 0.01 or 99.995 <= abs(v) < 100):
            return f"{v!s}{suffix}"
        return f"{v:,.2f}".rstrip("0").rstrip(".") + suffix
    label = str(value) if isinstance(value, int) else f"{value:,.6g}"
    return label + (" " + unit if unit and unit != "native" else "")


def pill(value: str) -> str:
    return f'<span class="pill {TONE.get(value, "quiet")}">{esc(human(value))}</span>'


def ribbon(pairs: list[tuple[str, int]]) -> str:
    """Stacked, explicitly counted outcomes, with a matching text key."""
    total = sum(n for _, n in pairs)
    if not total:
        return '<p class="muted">No observations</p>'
    rects = []
    labels = []
    start = 0
    for name, value in pairs:
        if not value:
            continue
        colour = {
            "counted_failure": "loss",
            "confirmed": "info",
            "improved": "teal",
            "under_review": "pending",
            "historical_only": "legacy",
            "cancelled": "cancel",
            "partial_credit": "partial",
        }.get(name, TONE.get(name, "quiet"))
        rects.append(f'<rect class="{colour}" x="{start}" y="0" width="{value}" height="1"/>')
        start += value
        labels.append(
            f'<li><i class="swatch {colour}"></i>{esc(human(name))} <b>{value:,}</b></li>'
        )
    return (
        f'<svg aria-hidden="true" class="ribbon" viewBox="0 0 {total} 1" preserveAspectRatio="none">'
        + "".join(rects)
        + '</svg><ul class="legend">'
        + "".join(labels)
        + "</ul>"
    )


def coverage(count: int, total: int) -> str:
    label = f"{count:,} / {total:,}"
    if not total:
        return esc(label)
    return (
        f'<span class="measure">{label}</span><progress aria-label="Matched evidence" '
        f'max="{total}" value="{count}">{label}</progress>'
    )


def paired_bars(a: float | None, b: float | None) -> tuple[str, str]:
    """Scale a pair from a shared zero. Signed or missing values keep text only."""
    if a is None or b is None or min(a, b) < 0 or not max(a, b):
        return "", ""

    def bar(value: float, series: str) -> str:
        width = (value / max(a or 0, b or 0)) * 1000
        return (
            f'<svg class="rate {series}" aria-hidden="true" viewBox="0 0 1000 1" preserveAspectRatio="none">'
            f'<rect x="0" y="0" width="{width:.6g}" height="1"/></svg>'
        )

    return bar(a, "reference"), bar(b, "candidate")


def facts(data: dict[str, Any]) -> str:
    return (
        '<dl class="facts">'
        + "".join(
            f"<div><dt>{esc(human(label))}</dt><dd>{esc(text(value))}</dd></div>"
            for label, value in data.items()
        )
        + "</dl>"
    )


def raw(title: str, data: object) -> str:
    if data is None or data == {} or data == []:
        return ""
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    return f'<details class="record"><summary>{esc(title)}</summary><pre>{esc(encoded)}</pre></details>'


def note(message: str) -> str:
    return f'<p class="note">{esc(message)}</p>'


def headline(label: str, detail: str | None = None) -> str:
    extra = f"<small>{esc(detail)}</small>" if detail else ""
    return f"<strong>{esc(label)}</strong>{extra}"


def stats(items: list[tuple[str, str | int]]) -> str:
    return (
        '<dl class="stats">'
        + "".join(
            f"<div><dt>{esc(label)}</dt><dd>{esc(value)}</dd></div>" for label, value in items
        )
        + "</dl>"
    )


@dataclass
class Entry:
    cells: list[str]
    details: str
    category: str
    tags: str = ""


def table(
    head: list[str], rows: list[Entry], *, filter_label: str = "Status", empty: str = "No entries"
) -> str:
    """One summary per row. The disclosure controls and data work without scripting."""
    if not rows:
        return note(empty)
    layout = "c" + str(len(head))
    categories = sorted({r.category for r in rows})
    options = "".join(f'<option value="{esc(k)}">{esc(human(k))}</option>' for k in categories)
    bar = (
        '<div class="toolbar" hidden><label>Find <input type="search" autocomplete="off" placeholder="Search these rows"></label>'
        + f'<label>{esc(filter_label)} <select><option value="">All</option>{options}</select></label>'
        + '<button type="button" class="reset">Reset</button><output aria-live="polite"></output></div>'
    )
    header = (
        '<div class="grid headings '
        + layout
        + '" aria-hidden="true">'
        + "".join(f"<span>{esc(c)}</span>" for c in head)
        + "</div>"
    )
    content = []
    for r in rows:
        cells = "".join(
            f'<span class="cell"><span class="caption">{esc(label)}</span>{value}</span>'
            for label, value in zip(head, r.cells, strict=True)
        )
        content.append(
            f'<li data-kind="{esc(r.category)}" data-tags="{esc(r.tags)}">'
            f'<details class="item"><summary class="grid {layout}">{cells}</summary>'
            f'<div class="expanded">{r.details}</div></details></li>'
        )
    return (
        '<div class="listing">'
        + bar
        + '<p class="filter-state" hidden></p>'
        + header
        + '<ul class="items">'
        + "".join(content)
        + '</ul><p class="none" hidden>No matching rows. Change the filters or select Reset.</p></div>'
    )


def stamp(content: str) -> str:
    return (
        "'sha256-"
        + base64.b64encode(hashlib.sha256(content.encode("utf-8")).digest()).decode("ascii")
        + "'"
    )


@dataclass
class Page:
    kind: str
    title: str
    subtitle: str
    id: str
    status: str | None = None
    summary: str = ""
    sections: list[tuple[str, str]] = field(default_factory=list)
    evidence: dict[str, int] = field(default_factory=dict)

    def trace(self, paths: list[str]) -> str:
        links = []
        for path in dict.fromkeys(paths):
            i = self.evidence.setdefault(path, len(self.evidence) + 1)
            links.append(f'<a href="#evidence-{i}">Evidence {i}</a>')
        return '<div class="links">' + "".join(links) + "</div>" if links else ""

    def add(self, heading: str, body: str) -> None:
        self.sections.append((heading, body))

    def html(self) -> str:
        style = files(__package__).joinpath("report.css").read_text(encoding="utf-8")
        script = files(__package__).joinpath("report.js").read_text(encoding="utf-8")
        policy = (
            f"default-src 'none'; script-src {stamp(script)}; style-src {stamp(style)}; "
            "base-uri 'none'; form-action 'none'; object-src 'none'; connect-src 'none'"
        )
        sections = list(self.sections)
        if self.evidence:
            ordered = "".join(
                f'<li id="evidence-{i}" tabindex="-1"><code>{esc(path)}</code></li>'
                for path, i in self.evidence.items()
            )
            sections.append(
                (
                    "Evidence",
                    note(
                        "References identify original records in the saved archives. This file opens no external paths."
                    )
                    + f'<ol class="evidence">{ordered}</ol>',
                )
            )
        nav = "".join(
            f'<a href="#section-{i}">{esc(name)}</a>' for i, (name, _) in enumerate(sections)
        )
        body = "".join(
            f'<section aria-labelledby="section-{i}"><h2 id="section-{i}">{esc(name)}</h2>{block}</section>'
            for i, (name, block) in enumerate(sections)
        )
        verdict = pill(self.status) if self.status else ""
        return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{esc(policy)}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(self.title)} · LLM Analysis</title><style>{style}</style></head>
<body id="top"><a class="skip" href="#results">Skip to results</a>
<div class="paper">
<header><div class="brand"><svg aria-hidden="true" width="31" height="23" viewBox="0 0 31 23">
<path d="M1 22V10H7V22ZM12 22V1H18V22ZM23 22V6H29V22Z"/></svg>LLM Analysis</div>
<span class="small">{esc(self.kind)}</span><button hidden id="print" type="button">Print</button></header>
<main><div class="intro"><div class="eyebrow">{verdict}<span>Offline report</span></div>
<h1>{esc(self.title)}</h1><p>{esc(self.subtitle)}</p>{self.summary}</div>
<nav aria-label="Report contents">{nav}</nav><div id="results">{body}</div></main>
<footer><span>LLM Analysis {esc(__version__)} · Source record</span><code>{esc(self.id)}</code>
<a href="#top">Back to top</a></footer>
</div><script>{script}</script></body></html>
'''
