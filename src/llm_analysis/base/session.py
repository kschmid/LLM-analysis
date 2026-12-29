"""Ordered protocol execution with adaptive points and per-attempt workload reuse."""

from collections.abc import Iterator

from ..config import Generation, Point
from ..files import digest, joined, write_json
from ..transport import Json, parameters
from .capacity import Discovery, Finding, discover
from .checks import Case
from .corpus import Corpus, InsufficientSpace, fill, retrieval
from .evidence import Journal
from .numerical import layout, prefix, stream, trace_body
from .repeats import RepeatChecks
from .settings import Category, MeasurementProfile, grid, positions, supported
from .workloads import chat, fixed, performance_task, vision


def shared_limits(points: list[Point], framing: int, output: int) -> Iterator[tuple[int, int]]:
    for p in points:
        yield p.parallelism, p.context - framing - output


class Session:
    def __init__(
        self, journal: Journal, profile: MeasurementProfile, corpus: Corpus, generation: Generation
    ):
        self.log = journal
        self.options = journal.client.options
        self.endpoint = journal.client.profile
        self.codec = journal.codec
        self.settings = profile
        self.corpus = corpus
        self.generation = generation
        self.frame = self.options.framing_tokens
        self.output = profile.reserved_output
        self.points: list[Point] = []
        self.search: Discovery | None = None
        self.retrieved: set[tuple[int, int]] = set()
        self.controls: set[str] = set()
        self.recheck: str | None = None

    def body(self, fields: Json, output: int, *, timed: bool = False) -> Json:
        return {**fields, **parameters(self.endpoint, self.generation, output, stream=timed)}

    async def unavailable(self, category: Category, reason: str) -> None:
        await self.log.missing(
            Case(family=category, scenario=category, reserved_output=self.output), reason
        )

    async def run(self, *, conditional: bool = False) -> None:
        if conditional:
            self.log.repeat = RepeatChecks()
        if self.endpoint.prior_verified() and not conditional:
            self.points = self.endpoint.points()
        retrieval_started = False
        for category in self.settings.categories:
            if category == "load":
                output = min(16, self.output, self.endpoint.output_ceiling or self.output)
                await self.log.execute(
                    Case(family="load", scenario="basic", reserved_output=output),
                    [self.body(chat("Reply with the single word ready."), output, timed=True)],
                )
            elif category == "capacity":
                if self.log.repeat:
                    self.points = self.endpoint.points()
                else:
                    await self.capacity()
            elif category == "functional" and (
                "capacity" not in self.settings.categories or self.points
            ):
                for name, fields in fixed(self.settings):
                    await self.log.execute(
                        Case(family="functional", scenario=name, reserved_output=self.output),
                        [self.body(fields, self.output)],
                    )
            elif not self.points:
                await self.unavailable(category, "no_verified_operating_point")
            elif category == "retrieval":
                retrieval_started = True
                await self.retrieval_sweep()
            elif category == "numerical":
                await self.numerical()
            elif category == "performance":
                await self.performance()
            if self.log.repeat and self.points and self.log.repeat.doubt:
                await self.reconfirm(self.log.repeat.doubt, retrieval_started)
        if self.log.repeat and (
            reason := self.log.repeat.complete(
                self.settings.retrieval.selected(self.endpoint.points())
            )
        ):
            await self.reconfirm(reason, retrieval_started)

    async def reconfirm(self, reason: str, retrieval_started: bool) -> None:
        self.recheck = reason
        self.log.repeat = None
        # Do not silently repeat a retrieval or treat its answer as a capacity verdict.
        await self.capacity()
        if retrieval_started:
            await self.retrieval_sweep()

    def _retrieval(
        self, p: int, length: int, *, salt: str = "", timed: bool = False, output: int | None = None
    ) -> tuple[list[Json], list[list[Json]]]:
        bodies = []
        records = []
        for i in range(p):
            doc = self.corpus.documents[i % len(self.corpus.documents)]
            ids, expected = retrieval(
                self.codec, doc, self.settings.retrieval, self.settings.seed, i, length, salt=salt
            )
            bodies.append(self.body(self.codec.wire(ids), output or self.output, timed=timed))
            records.append(expected)
        return bodies, records

    async def capacity(self) -> None:

        async def measure(point: Point, reason: str, retry: int) -> Finding:
            p = point.parallelism
            length = point.context - self.output - self.frame
            combined = "retrieval" in self.settings.categories and (p, length) not in self.retrieved
            case = Case(
                family="capacity",
                scenario="retrieval" if combined else "fill",
                parallelism=p,
                context=point.context,
                input_tokens=length,
                framing_tokens=self.frame,
                reserved_output=self.output,
                selection=reason,
                retry=retry,
            )
            bodies: list[Json] = []
            if combined:
                try:
                    bodies, case.records = await joined(self._retrieval, p, length)
                except InsufficientSpace as exc:
                    await self.log.missing(
                        case.model_copy(update={"family": "retrieval"}), str(exc)
                    )
                    case.scenario = "fill"
            if not bodies:
                try:
                    for i in range(p):
                        doc = self.corpus.documents[i % len(self.corpus.documents)]
                        ids = await joined(fill, self.codec, doc, length, f"{i:08x}\n")
                        bodies.append(self.body(await joined(self.codec.wire, ids), self.output))
                except InsufficientSpace as exc:
                    return await self.log.missing(case, str(exc))
            finding = await self.log.execute(case, bodies)
            if case.records and finding.verdict == "confirmed":
                self.retrieved.add((p, length))
            return finding

        def save(data: Discovery) -> None:
            write_json(self.log.path / "discovery.json", data.model_dump())

        self.search = await discover(
            self.log.points,
            self.settings.search,
            measure,
            minimum_context=self.output + self.frame + 1,
            save=save,
        )
        issue = self.log.capacity.problem
        if issue and issue not in self.search.uncertainties:
            self.search.uncertainties.append(issue)
            await joined(save, self.search)
        self.points = self.search.maxima
        self.log.points = self.points

    async def retrieval_sweep(self) -> None:
        requested = self.settings.retrieval.sweep_parallelism
        selected = self.settings.retrieval.selected(self.points)
        if requested:
            for streams in sorted(set(requested) - {pt.parallelism for pt in selected}):
                await self.log.missing(
                    Case(
                        family="retrieval",
                        scenario="retrieval",
                        parallelism=streams,
                        reserved_output=self.output,
                    ),
                    "outside_verified_point",
                )
        for p, limit in shared_limits(selected, self.frame, self.output):
            if limit < 1:
                await self.log.missing(
                    Case(
                        family="retrieval",
                        scenario="retrieval",
                        parallelism=p,
                        context=limit + self.frame + self.output,
                        reserved_output=self.output,
                    ),
                    "insufficient_space",
                )
                continue
            for length in grid(limit, self.settings.minimum_length):
                if (p, length) in self.retrieved:
                    continue
                self.retrieved.add((p, length))
                case = Case(
                    family="retrieval",
                    scenario="retrieval",
                    parallelism=p,
                    context=length + self.frame + self.output,
                    input_tokens=length,
                    framing_tokens=self.frame,
                    reserved_output=self.output,
                )
                try:
                    bodies, case.records = await joined(self._retrieval, p, length)
                    await self.log.execute(case, bodies)
                except InsufficientSpace as exc:
                    await self.log.missing(case, str(exc))

    async def _trace(self, streams: list[Json]) -> None:
        cfg = self.settings.numerical
        lengths = [len(s["prefix"]) for s in streams]
        steps = max(len(s["continuation"]) for s in streams)
        case = Case(
            family="numerical",
            scenario="decode",
            parallelism=len(streams),
            context=max(lengths) + self.frame + steps,
            input_tokens=max(lengths),
            framing_tokens=self.frame,
            reserved_output=steps,
            layout=[s["slot"] for s in streams],
            document=streams[0]["document"],
            probability_depth=cfg.top_k,
        )
        request = trace_body(
            self.endpoint.endpoint.model, streams, cfg.top_k, self.generation.reasoning_effort
        )
        if len(streams) == 1:
            key = digest(request)
            if key in self.controls:
                return
            self.controls.add(key)
        await self.log.execute(case, [request])

    async def numerical(self) -> None:
        cfg = self.settings.numerical
        if not self.options.probabilities or not self.codec.available:
            await self.unavailable("numerical", "probabilities_or_exact_tokenizer_unavailable")
            return
        limit = supported(self.points, 1) - self.frame - self.output
        if limit < 1:
            await self.unavailable("numerical", "insufficient_space")
            return
        selected = positions(limit, self.settings.minimum_length, tuple(cfg.offsets))
        if not selected:
            await self.unavailable("numerical", "no_valid_positions")
        for logical, doc in enumerate(self.corpus.documents):
            for n in selected:
                case = Case(
                    family="numerical",
                    scenario="prefill",
                    input_tokens=n,
                    context=n + self.frame + 1,
                    framing_tokens=self.frame,
                    reserved_output=1,
                    document=doc.id,
                    probability_depth=cfg.top_k,
                )
                try:
                    fields = await joined(self.codec.wire, await joined(prefix, self.codec, doc, n))
                    if "messages" in fields:
                        fields.update(logprobs=True, top_logprobs=cfg.top_k)
                    else:
                        fields.update(logprobs=cfg.top_k)
                    await self.log.execute(case, [self.body(fields, 1)])
                    if self.options.decode_trace:
                        await self._trace(
                            [
                                await joined(
                                    stream,
                                    self.codec,
                                    self.corpus,
                                    self.settings,
                                    logical,
                                    0,
                                    n,
                                    cfg.steps,
                                )
                            ]
                        )
                except InsufficientSpace as exc:
                    await self.log.missing(case, str(exc))
        if not cfg.concurrent:
            return
        for slots in cfg.layouts:
            p = len(slots)
            usable = supported(self.points, p) - self.frame - max(self.output, cfg.steps)
            case = Case(
                family="numerical",
                scenario="decode",
                parallelism=p,
                layout=slots,
                reserved_output=cfg.steps,
            )
            if not self.options.decode_trace:
                await self.log.missing(case, "unverified_decode_path")
                continue
            if usable <= 0 or max(slots) >= max(pt.parallelism for pt in self.points):
                await self.log.missing(case, "layout_outside_verified_points")
                continue
            lengths = cfg.concurrent_lengths or sorted(
                {min(usable, self.settings.minimum_length), usable}
            )
            for n in lengths:
                if n > usable:
                    await self.log.missing(
                        case.model_copy(update={"input_tokens": n}), "prefix_outside_verified_point"
                    )
                    continue
                try:
                    group = await joined(layout, self.codec, self.corpus, self.settings, slots, n)
                    for i in slots:
                        control = await joined(
                            stream, self.codec, self.corpus, self.settings, i, i, n - i, cfg.steps
                        )
                        await self._trace([control])
                    await self._trace(group)
                except InsufficientSpace as exc:
                    await self.log.missing(case, str(exc))

    async def performance(self) -> None:
        cfg = self.settings.performance
        maximum = max(p.parallelism for p in self.points)
        layouts = [list(range(p)) for p in grid(maximum, 1)]
        if cfg.irregular:
            layouts.extend(
                [
                    slots
                    for slots in self.settings.numerical.layouts
                    if slots not in layouts and max(slots) < maximum
                ]
            )
        for slots in layouts:
            p = len(slots)
            irregular = slots != list(range(p))
            available = supported(self.points, p) - self.frame - cfg.outputs
            if (irregular and not self.options.slot_control) or available < 1:
                reason = "slot_control_unavailable" if irregular else "no_input_budget"
                await self.log.missing(
                    Case(
                        family="performance",
                        scenario="sweep",
                        layout=slots,
                        parallelism=p,
                        reserved_output=cfg.outputs,
                    ),
                    reason,
                )
                continue
            lengths = cfg.lengths or sorted(
                {min(available, self.settings.minimum_length), available}
            )
            for repetition in range(cfg.repetitions):
                for n in lengths:
                    if n > available:
                        await self.log.missing(
                            Case(
                                family="performance",
                                scenario="sweep",
                                layout=slots,
                                input_tokens=n,
                                parallelism=p,
                                reserved_output=cfg.outputs,
                            ),
                            "outside_verified_point",
                        )
                        continue
                    for name in ("code", "prose", "lookup"):
                        await self._speed_case(slots, n, repetition, name)
                if self.settings.vision:
                    await self._speed_case(slots, None, repetition, "vision")
                    if cfg.mixed_vision and p > 1:
                        await self._speed_case(slots, None, repetition, "mixed_vision")

    async def _speed_case(
        self, slots: list[int], n: int | None, repetition: int, name: str
    ) -> None:
        cfg = self.settings.performance
        case = Case(
            family="performance",
            scenario=name,
            layout=slots,
            parallelism=len(slots),
            repetition=repetition,
            reserved_output=cfg.outputs,
            input_tokens=n,
            context=n + self.frame + cfg.outputs if n else 0,
            framing_tokens=self.frame,
        )
        salt = f"speed/{slots}/{name}/{n}/{repetition}"

        def prepare() -> list[Json]:
            if name == "lookup" and n:
                bodies, case.records = self._retrieval(
                    len(slots), n, salt=salt, timed=True, output=cfg.outputs
                )
            else:
                bodies = []
                for i, slot in enumerate(slots):
                    if name == "vision" or (name == "mixed_vision" and i == 0):
                        fields = vision(int(digest([salt, slot])[:16], 16))
                    elif name == "mixed_vision":
                        fields = chat(
                            digest([salt, slot])[:12]
                            + performance_task("prose", 0, slot, repetition)
                        )
                    elif n:
                        doc = next((d for d in self.corpus.documents if d.kind == name), None)
                        if not doc:
                            raise InsufficientSpace("required_document_class_absent")
                        suffix = self.codec.encode(performance_task(name, n, slot, repetition))
                        if len(suffix) >= n:
                            raise InsufficientSpace("no_space_for_task")
                        tag = f"{digest([salt, slot])[:12]}\n"
                        tokens = fill(self.codec, doc, n - len(suffix), tag) + suffix
                        fields = self.codec.wire(tokens)
                    else:
                        raise InsufficientSpace("missing_length")
                    bodies.append(self.body(fields, cfg.outputs, timed=True))
            if slots != list(range(len(slots))):
                for body, slot in zip(bodies, slots, strict=True):
                    body["slot_id"] = slot
            return bodies

        try:
            bodies = await joined(prepare)
        except InsufficientSpace as exc:
            await self.log.missing(case, str(exc))
            return
        if "warm" in cfg.cache and cfg.cache[0] == "warm":
            prime = case.model_copy(update={"warmup": True, "cache": None})
            await self.log.execute(prime, bodies)
        for state in cfg.cache:
            await self.log.execute(case.model_copy(update={"cache": state}), bodies)
