"""Frozen source documents, deterministic variants and exact token placement."""

from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from ..config import Count, Interface, Name, Text, Versioned
from ..files import IntegrityError, Invalid, canonical, digest, file_digest, read_json, write_json
from .settings import Kind, MeasurementProfile, Retrieval


class Document(Versioned):
    id: Name
    kind: Kind
    text: Text
    continuation: Text


class Corpus(Versioned):
    origin: Text
    terms: Literal["CC0-1.0"]
    documents: list[Document] = Field(min_length=1)
    generator: str = "survey-v1"
    seed: Count = 1907
    additional: Count = 0


def source() -> Corpus:
    return Corpus.model_validate(read_json(Path(__file__).with_name("corpus.json")))


def number(seed: int, *parts: object) -> int:
    return int.from_bytes(hashlib.sha256(canonical([seed, *parts])).digest()[:8], "big")


def generate(profile: MeasurementProfile) -> Corpus:
    corpus = source()
    corpus.documents = [d for d in corpus.documents if d.kind in profile.classes]
    corpus.seed = profile.seed
    corpus.additional = profile.additional_documents
    for i in range(corpus.additional):
        n = number(profile.seed, "station", i)
        original = corpus.documents[n % (len(corpus.documents) - i)]
        key = f"{n:016x}"
        heading = {
            "code": f"# Station {key}\n",
            "structured": f'{{"station":"{key}"}}\n',
            "mathematics": f"Grid {key} has side length {n % 19 + 4}.\n",
            "tools": f"Conversation {key}\n",
            "multilingual": f"Messstelle {key}. Cuaderno {n % 137}.\n",
            "prose": f"Station {key} received {n % 83 + 1} samples on day {n % 29 + 1}.\n",
        }[original.kind]
        corpus.documents.append(
            original.model_copy(
                update={"id": f"{original.id}-{i}", "text": heading + original.text}
            )
        )
    return corpus


def preserve(corpus: Corpus, store: Path, *, export_root: Path | None = None) -> Path:
    """A content-addressed document set shared across endpoints and installations."""
    contents = corpus.model_dump()
    key = digest(contents)
    path = store / key[:2] / (key + ".json")
    if export_root is not None:
        from ..managed import output_path

        path = output_path(path, export_root)
    if not path.exists():
        with contextlib.suppress(FileExistsError):
            write_json(path, contents, replace=False)
    if path.is_symlink() or digest(read_json(path)) != key:
        raise IntegrityError("Existing corpus differs from frozen inputs")
    return path


class InsufficientSpace(Exception):
    """The requested workload cannot be represented within the exact input length."""


class Codec:
    """No network resolution and no character-to-token approximation."""

    def __init__(self, options: Interface):
        self.options = options
        self.backend: Any = None
        if options.tokenizer == "tokenizers":
            from importlib import import_module

            path = Path(options.tokenizer_file or "")
            if file_digest(path) != options.tokenizer_sha256:
                raise IntegrityError("Local tokenizer differs from the declared file")
            try:
                tokenizer = import_module("tokenizers").Tokenizer
            except ImportError:
                raise Invalid("Install llm-analysis[tokenizer] for a tokenizer JSON file") from None
            self.backend = tokenizer.from_file(str(path))
            self.backend.no_padding()
            self.backend.no_truncation()

    @property
    def available(self) -> bool:
        return self.options.tokenizer != "unavailable"

    def valid_token(self, token: int) -> bool:
        if type(token) is not int or token < 0 or token > 0xFFFFFFFF:
            return False
        return token < 256 if self.backend is None else self.backend.id_to_token(token) is not None

    def encode(self, text: str) -> list[int]:
        if not self.available:
            raise InsufficientSpace("exact_tokenizer_unavailable")
        if self.backend is None:
            return list(text.encode("utf-8"))
        return self.backend.encode(text, add_special_tokens=False).ids

    def decode(self, tokens: list[int]) -> str:
        if self.backend is None:
            try:
                return bytes(tokens).decode("utf-8")
            except UnicodeError:
                raise InsufficientSpace("split_unicode_character") from None
        return self.backend.decode(tokens, skip_special_tokens=False)

    def wire(self, tokens: list[int]) -> dict[str, Any]:
        if self.options.input_mode == "completion_ids":
            return {"prompt": tokens}
        text = self.decode(tokens)
        if self.encode(text) != tokens:
            raise InsufficientSpace("text_roundtrip_changed_tokens")
        if self.options.input_mode == "chat":
            return {"messages": [{"role": "user", "content": text}]}
        return {"prompt": text}


def fill(codec: Codec, doc: Document, n: int, tag: str = "") -> list[int]:
    """Repeat one frozen token block. Prefixes of different lengths stay identical."""
    if n <= 0:
        return []
    tokens = codec.encode(tag + doc.text + "\n")
    if not tokens:
        raise InsufficientSpace("empty_token_block")
    q, r = divmod(n, len(tokens))
    return tokens * q + tokens[:r]


def retrieval(
    codec: Codec,
    doc: Document,
    task: Retrieval,
    seed: int,
    stream: int,
    length: int,
    *,
    salt: str = "",
) -> tuple[list[int], list[dict[str, Any]]]:
    """Record coordinates count tokens from the beginning of the document, zero based."""
    if length <= 0:
        raise InsufficientSpace("no_input_budget")
    key = f"{number(seed, salt, doc.id, stream, length):016x}"
    tag = codec.encode(f"Log {key}\n")
    records: list[dict[str, Any]] = []
    for i, fraction in enumerate(task.fractions):
        value = f"{number(seed, key, i) % 100_000_000:08d}"
        records.append(
            {
                "label": f"R{i + 1}",
                "expected": value,
                "fraction": fraction,
                "position": int(fraction * length),
            }
        )
    query = codec.encode(
        "\nReturn the codes in order for "
        + ", ".join(r["label"] for r in records)
        + ". Reply only with a JSON array of strings. Keep leading zeros.\n"
    )
    cursor = 0
    tokens = []
    for index, record in enumerate(records):
        start = record["position"]
        if start < cursor or (index == 0 and start < len(tag)):
            raise InsufficientSpace("records_overlap")
        block = codec.encode(f"\n{record['label']} code = {record['expected']}\n")
        if record["expected"] not in codec.decode(block):
            raise InsufficientSpace("tokenizer_cannot_represent_code")
        if not index:
            tokens.extend(tag)
        tokens.extend(fill(codec, doc, start - len(tokens)))
        tokens.extend(block)
        cursor = len(tokens)
        record["end"] = cursor
    if cursor + len(query) > length:
        raise InsufficientSpace("no_space_for_query")
    tokens.extend(fill(codec, doc, length - len(query) - len(tokens)))
    tokens.extend(query)
    return tokens, records
