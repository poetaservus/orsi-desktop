"""Bounded, provider-neutral presentation data. No tool or execution authority."""
from __future__ import annotations

import csv
from io import StringIO
import json
import logging
import math
from time import perf_counter
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

MAX_BYTES = 100 * 1024
MARKER = "```orsi_irui"
RESERVED = {"__proto__", "constructor", "prototype"}
log = logging.getLogger(__name__)
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")]
Number = Annotated[Union[int, float], Field(ge=-1e100, le=1e100)]
Cell = Union[Annotated[str, Field(max_length=256)], Number, None]
IRUIIssue = Literal["invalid_json", "invalid_schema", "unsupported_version", "display_limit",
                    "incomplete_panel", "multiple_panels", "trailing_text", "no_panel"]
ISSUES = frozenset(IRUIIssue.__args__)


def issue_notice(issue):
    if issue == "no_panel":
        return "This reply contains text only; no interactive panel was generated."
    if issue == "unsupported_version":
        return "This interactive panel uses an unsupported format. Its text summary is shown instead."
    if issue == "display_limit":
        return "The interactive panel exceeded the display limits. Its text summary is shown instead."
    return "The interactive panel could not be displayed. Its text summary is shown instead."


def safe_interactive_event(value):
    if not isinstance(value, dict) or value.get("event") != "interactive_response":
        return None
    issue = value.get("issue")
    if issue is not None and (not isinstance(issue, str) or issue not in ISSUES):
        return None
    event = {"event": "interactive_response", "issue": issue}
    for key in ("requested", "returned", "fallback"):
        event[key] = value.get(key) if type(value.get(key)) is bool else None
    for key, limit in (("bytes", 4 * 1024 * 1024), ("nodes", 100), ("parse_ms", 60000)):
        item = value.get(key)
        event[key] = item if type(item) is int and 0 <= item <= limit else None
    return event


def _record_presentation(value, document, issue, started):
    event = safe_interactive_event({"event": "interactive_response", "issue": issue,
        "requested": True, "returned": document is not None, "fallback": document is None,
        "bytes": len(str(value).encode("utf-8", errors="replace")),
        "nodes": sum(1 for _ in nodes(document.root)) if document else 0,
        "parse_ms": round((perf_counter() - started) * 1000)})
    log.info("Interactive response: returned=%s issue=%s bytes=%s nodes=%s parse_ms=%s",
             event["returned"], event["issue"], event["bytes"], event["nodes"], event["parse_ms"],
             extra={"orsi_interactive_diagnostic": event})


def _validation_issue(exc):
    if isinstance(exc, json.JSONDecodeError):
        return "invalid_json"
    if isinstance(exc, ValidationError):
        errors = exc.errors(include_input=False, include_context=False, include_url=False)
        if any(error["loc"] == ("version",) and error["type"] == "literal_error" for error in errors):
            return "unsupported_version"
        if any(error["type"] in {"too_long", "less_than_equal"} or error["msg"] in {
                "Value error, Node identity/count/depth limit exceeded.",
                "Value error, Dataset cell limit exceeded.",
                "Value error, Rendered table limit exceeded."} for error in errors):
            return "display_limit"
    if exc.args and exc.args[0] in {"IRUI byte limit exceeded.", "IRUI JSON nesting limit exceeded."}:
        return "display_limit"
    return "invalid_schema"


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True,
                              allow_inf_nan=False, hide_input_in_errors=True)


class Column(Spec):
    key: Identifier
    label: str = Field(min_length=1, max_length=80)
    type: Literal["text", "number"]


class Dataset(Spec):
    id: Identifier
    columns: tuple[Column, ...] = Field(min_length=1, max_length=10)
    rows: tuple[dict[Identifier, Cell], ...] = Field(max_length=200)

    @model_validator(mode="after")
    def typed_rows(self):
        keys = [c.key for c in self.columns]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate dataset column.")
        for row in self.rows:
            if set(row) != set(keys):
                raise ValueError("Rows must match declared columns.")
            for column in self.columns:
                value = row[column.key]
                if value is not None and (type(value) is str) != (column.type == "text"):
                    raise ValueError("Cell type does not match its column.")
        return self


class Format(Spec):
    style: Literal["number", "compact", "percent"] = "number"
    precision: int = Field(default=2, ge=0, le=6)


class Binding(Spec):
    dataset: Identifier
    column: Identifier
    operation: Literal["sum", "mean", "min", "max", "count"]


class Text(Spec):
    kind: Literal["text"]
    id: Identifier
    text: str = Field(max_length=1000)
    tone: Literal["default", "muted", "heading"] = "default"


class Metric(Spec):
    kind: Literal["metric"]
    id: Identifier
    label: str = Field(min_length=1, max_length=100)
    value: Cell = None
    binding: Binding | None = None
    format: Format = Format()
    unit: str = Field(default="", max_length=32)

    @model_validator(mode="after")
    def one_value(self):
        if self.binding is not None and self.value is not None:
            raise ValueError("A metric uses a value or a binding.")
        return self


class Container(Spec):
    kind: Literal["row", "column", "grid", "card"]
    id: Identifier
    children: tuple["Node", ...] = Field(min_length=1, max_length=20)
    columns: int | None = Field(default=None, ge=1, le=4)

    @model_validator(mode="after")
    def grid_columns(self):
        if self.columns is not None and self.kind != "grid":
            raise ValueError("Only grids specify columns.")
        return self


class Divider(Spec):
    kind: Literal["divider"]
    id: Identifier


class Table(Spec):
    kind: Literal["table"]
    id: Identifier
    dataset: Identifier
    caption: str = Field(default="", max_length=120)


class Series(Spec):
    column: Identifier
    label: str | None = Field(default=None, min_length=1, max_length=60)


class LineChart(Spec):
    kind: Literal["lineChart"]
    id: Identifier
    dataset: Identifier
    x: Identifier
    axis: Literal["category", "number"] = "category"
    series: tuple[Series, ...] = Field(min_length=1, max_length=5)
    title: str = Field(default="", max_length=120)


class Option(Spec):
    id: Identifier
    label: str = Field(min_length=1, max_length=80)
    value: Union[Annotated[str, Field(max_length=256)], Number]


class Choice(Spec):
    kind: Literal["choice"]
    id: Identifier
    label: str = Field(min_length=1, max_length=100)
    dataset: Identifier
    column: Identifier
    options: tuple[Option, ...] = Field(min_length=1, max_length=20)
    initial: Identifier | None = None


class Toggle(Spec):
    kind: Literal["toggle"]
    id: Identifier
    label: str = Field(min_length=1, max_length=100)
    dataset: Identifier
    column: Identifier
    value: Union[Annotated[str, Field(max_length=256)], Number]
    initial: bool = False


class Range(Spec):
    kind: Literal["range"]
    id: Identifier
    label: str = Field(min_length=1, max_length=100)
    dataset: Identifier
    column: Identifier
    minimum: Number
    maximum: Number
    step: Number
    initial: Number

    @model_validator(mode="after")
    def bounded_steps(self):
        if not self.minimum < self.maximum or self.step <= 0:
            raise ValueError("Invalid range interval.")
        steps = (self.maximum - self.minimum) / self.step
        initial = (self.initial - self.minimum) / self.step
        if (not math.isfinite(steps) or not 1 <= steps <= 1000
                or not math.isclose(steps, round(steps), abs_tol=1e-8)
                or not self.minimum <= self.initial <= self.maximum
                or not math.isclose(initial, round(initial), abs_tol=1e-8)):
            raise ValueError("Range requires bounded whole steps and a valid initial value.")
        return self


Node = Annotated[Union[Text, Metric, Container, Divider, Table, LineChart, Choice, Toggle, Range],
                 Field(discriminator="kind")]
Container.model_rebuild()


def nodes(root):
    pending = [(root, 1)]
    while pending:
        node, depth = pending.pop()
        yield node, depth
        if isinstance(node, Container):
            pending.extend((child, depth + 1) for child in reversed(node.children))


class IRUIDocument(Spec):
    version: Literal["irui/0.1"]
    title: str = Field(min_length=1, max_length=120)
    fallbackText: str = Field(min_length=1, max_length=4000)
    datasets: tuple[Dataset, ...] = Field(default=(), max_length=10)
    root: Node

    @model_validator(mode="after")
    def semantic_limits(self):
        data = {d.id: d for d in self.datasets}
        if len(data) != len(self.datasets) or not self.fallbackText.strip():
            raise ValueError("Datasets must be unique and fallback nonempty.")
        if sum(len(d.rows) * len(d.columns) for d in self.datasets) > 2000:
            raise ValueError("Dataset cell limit exceeded.")
        seen, cells, points = set(), 0, 0
        for node, depth in nodes(self.root):
            if node.id in seen or depth > 6 or len(seen) >= 100:
                raise ValueError("Node identity/count/depth limit exceeded.")
            seen.add(node.id)
            binding = node.binding if isinstance(node, Metric) else None
            reference = binding or node
            if not hasattr(reference, "dataset"):
                continue
            dataset = data.get(reference.dataset)
            if dataset is None:
                raise ValueError("Unknown dataset reference.")
            columns = {c.key: c.type for c in dataset.columns}
            column = getattr(reference, "column", None)
            if column is not None and column not in columns:
                raise ValueError("Unknown column reference.")
            if binding and binding.operation != "count" and columns[column] != "number":
                raise ValueError("Numeric metric requires a numeric column.")
            if isinstance(node, Table):
                cells += len(dataset.rows) * len(columns)
                if len(dataset.rows) > 100 or cells > 600:
                    raise ValueError("Rendered table limit exceeded.")
            if isinstance(node, LineChart):
                keys = [s.column for s in node.series]
                points += len(dataset.rows) * len(keys)
                if (len(set(keys)) != len(keys) or points > 1000
                        or columns.get(node.x) != ("text" if node.axis == "category" else "number")
                        or any(columns.get(k) != "number" or k == node.x for k in keys)):
                    raise ValueError("Invalid chart columns or point budget.")
                xs = [row[node.x] for row in dataset.rows]
                if any(x is None for x in xs) or (node.axis == "number" and
                        any(a >= b for a, b in zip(xs, xs[1:]))):
                    raise ValueError("Chart x values must be present and ordered.")
            if isinstance(node, (Choice, Toggle)):
                values = [option.value for option in node.options] if isinstance(node, Choice) else [node.value]
                for v in values:
                    if not any((isinstance(v, str) == isinstance(row[column], str))
                               and v == row[column] for row in dataset.rows):
                        raise ValueError("Control values must occur in their column.")
                if isinstance(node, Choice):
                    ids = [o.id for o in node.options]
                    if (len(set(ids)) != len(ids) or len(set(values)) != len(values)
                            or node.initial is not None and node.initial not in ids):
                        raise ValueError("Invalid choice options or initial value.")
            if isinstance(node, Range) and columns[column] != "number":
                raise ValueError("Ranges require a numeric column.")
        return self


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result or key in RESERVED:
            raise ValueError("Duplicate or reserved JSON field.")
        result[key] = value
    return result


def _constant(_):
    raise ValueError("Nonfinite JSON number.")


def bounded_json(payload: str):
    if len(payload) > MAX_BYTES or len(payload.encode("utf-8")) > MAX_BYTES:
        raise ValueError("IRUI byte limit exceeded.")
    depth, quoted, escaped = 0, False, False
    for char in payload:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > 32:
                raise ValueError("IRUI JSON nesting limit exceeded.")
        elif char in "]}":
            depth -= 1
    result = json.loads(payload, object_pairs_hook=_object, parse_constant=_constant)
    # Escaped lone surrogates must also be rejected.
    json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return result


def validate_document(value) -> IRUIDocument:
    if isinstance(value, IRUIDocument):
        value = value.model_dump(mode="json", exclude_none=True)
    payload = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
    bounded_json(payload)
    return IRUIDocument.model_validate_json(payload)


def restored_document(value):
    try:
        return validate_document(value) if value is not None else None
    except (ValueError, TypeError, RecursionError, OverflowError):
        return None


def interactive_preview(text: str) -> str:
    from app.conversation.questions import _fences
    fences = list(_fences(text))
    for start, _, language, _, _ in fences:
        if language == "orsi_irui":
            return text[:start].rstrip()
    start = text.rfind("\n") + 1
    tail = text[start:]
    closing = any(done and first <= start < end for first, end, _, _, done in fences)
    if tail and not closing and MARKER.startswith(tail):
        return text[:start].rstrip()
    return text


def present_interactive(answer, *, requested: bool, completed: bool = True, diagnostics: bool = True):
    from app.conversation.questions import _fences
    from app.inference.completion import CompletionText
    value = CompletionText(answer)
    if not requested:
        return CompletionText(value, interactive_response=None, interactive_issue=None)
    started = perf_counter()
    fences = [(a, b, p, done) for a, b, lang, p, done in _fences(str(value)) if lang == "orsi_irui"]
    document = None
    fallback = ""
    issue = "multiple_panels" if len(fences) > 1 else "no_panel"
    if len(fences) == 1:
        start, end, payload, closed = fences[0]
        issue = "incomplete_panel"
        if closed:
            try:
                candidate = validate_document(payload)
                fallback = candidate.fallbackText
                if completed and not value.completion.incomplete and not str(value)[end:].strip():
                    document = candidate
                    issue = None
                elif completed and not value.completion.incomplete:
                    issue = "trailing_text"
            except (ValueError, TypeError, RecursionError, OverflowError) as exc:
                issue = _validation_issue(exc)
                try:
                    raw = bounded_json(payload)
                    text = raw.get("fallbackText") if isinstance(raw, dict) else None
                    if isinstance(text, str) and 0 < len(text) <= 4000:
                        fallback = text
                except (ValueError, TypeError, RecursionError, OverflowError):
                    pass
    readable = str(value)
    for start, end, *_ in reversed(fences):
        readable = readable[:start] + readable[end:]
    if not fences:
        preview = interactive_preview(str(value))
        issue = "incomplete_panel" if preview != str(value) else "no_panel"
        if diagnostics:
            _record_presentation(value, None, issue, started)
        if preview != str(value):
            return CompletionText(preview or "Interactive response unavailable. Please ask for a text response.",
                                  value.completion, value.completion_history,
                                  status_message=value.status_message, interactive_response=None, interactive_issue=issue)
        protected_example = bool(list(_fences(str(value)))) or any(
            line.lstrip().startswith(">") for line in str(value).splitlines())
        return CompletionText(value, interactive_response=None,
                              interactive_issue=None if protected_example else "no_panel")
    readable = readable.strip()
    if fallback and fallback not in readable:
        readable = (readable + "\n\n" + fallback).strip()
    if diagnostics:
        _record_presentation(value, document, issue, started)
    return CompletionText(readable or "Interactive response unavailable. Please ask for a text response.",
                          value.completion, value.completion_history, status_message=value.status_message,
                          openai_response=value.openai_response, generated_images=value.generated_images,
                          question_batch=None, interactive_response=document, interactive_issue=issue)


def filtered_rows(document, dataset_id, state):
    dataset = next(d for d in document.datasets if d.id == dataset_id)
    rows = list(dataset.rows)
    for node, _ in nodes(document.root):
        if not isinstance(node, (Choice, Toggle, Range)) or node.dataset != dataset_id:
            continue
        selected = state.get(node.id, node.initial)
        if isinstance(node, Choice):
            option = next((o for o in node.options if o.id == selected), None)
            if option is not None:
                rows = [r for r in rows if r[node.column] == option.value]
        elif isinstance(node, Toggle):
            if selected:
                rows = [r for r in rows if r[node.column] == node.value]
        else:
            rows = [r for r in rows if r[node.column] is not None and r[node.column] <= selected]
    return rows


def metric_value(node, rows):
    if node.binding is None:
        return node.value
    values = [r[node.binding.column] for r in rows if r[node.binding.column] is not None]
    operation = node.binding.operation
    if operation == "count":
        return len(values)
    if not values:
        return None
    if operation == "sum":
        return math.fsum(values)
    if operation == "mean":
        return math.fsum(values) / len(values)
    return min(values) if operation == "min" else max(values)


def format_value(value, formatting=None):
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    formatting = formatting or Format()
    suffix = ""
    if formatting.style == "percent":
        value, suffix = value * 100, "%"
    elif formatting.style == "compact":
        for scale, label in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
            if abs(value) >= scale:
                value, suffix = value / scale, label
                break
    return f"{value:,.{formatting.precision}f}" + suffix


def csv_text(columns, rows):
    def safe(value):
        if value is None:
            return ""
        if isinstance(value, str) and (value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))):
            return "'" + value
        return value
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\r\n")
    writer.writerow([safe(c.label) for c in columns])
    writer.writerows([safe(row[c.key]) for c in columns] for row in rows)
    return output.getvalue()


# Small, complete reference documents teach composition as well as wire shape.
# Their data is illustrative, never a source for the user's answer.
_COMPOSITION_EXAMPLES = (
    {
        "version": "irui/0.1", "title": "Synthetic example: compare two approaches",
        "fallbackText": "Illustrative comparison: Approach A favors simplicity; Approach B favors flexibility. Choose according to the requirement.",
        "datasets": [],
        "root": {"kind": "column", "id": "comparison", "children": [
            {"kind": "text", "id": "heading", "tone": "heading", "text": "Two approaches"},
            {"kind": "grid", "id": "options", "columns": 2, "children": [
                {"kind": "card", "id": "simple", "children": [
                    {"kind": "text", "id": "simpleTitle", "tone": "heading", "text": "Approach A"},
                    {"kind": "text", "id": "simpleBody", "text": "Favors simplicity."}]},
                {"kind": "card", "id": "flexible", "children": [
                    {"kind": "text", "id": "flexibleTitle", "tone": "heading", "text": "Approach B"},
                    {"kind": "text", "id": "flexibleBody", "text": "Favors flexibility."}]}]},
            {"kind": "divider", "id": "decisionBoundary"},
            {"kind": "text", "id": "decision", "text": "Choose according to the requirement."}]},
    },
    {
        "version": "irui/0.1", "title": "Synthetic example: inspect a trend",
        "fallbackText": "Illustrative data: Step 1, Ready, 5; Step 2, Active, 10. Total: 15. Filters change only the displayed subset.",
        "datasets": [{"id": "steps", "columns": [
            {"key": "step", "label": "Step", "type": "text"},
            {"key": "status", "label": "Status", "type": "text"},
            {"key": "amount", "label": "Amount", "type": "number"}],
            "rows": [{"step": "Step 1", "status": "Ready", "amount": 5},
                     {"step": "Step 2", "status": "Active", "amount": 10}]}],
        "root": {"kind": "column", "id": "overview", "children": [
            {"kind": "card", "id": "summary", "children": [
                {"kind": "metric", "id": "total", "label": "Total amount",
                 "binding": {"dataset": "steps", "column": "amount", "operation": "sum"}}]},
            {"kind": "row", "id": "filters", "children": [
                {"kind": "choice", "id": "status", "label": "Status", "dataset": "steps", "column": "status",
                 "options": [{"id": "ready", "label": "Ready", "value": "Ready"},
                             {"id": "active", "label": "Active", "value": "Active"}], "initial": None},
                {"kind": "toggle", "id": "readyOnly", "label": "Ready only", "dataset": "steps",
                 "column": "status", "value": "Ready", "initial": False},
                {"kind": "range", "id": "ceiling", "label": "Maximum amount", "dataset": "steps",
                 "column": "amount", "minimum": 0, "maximum": 10, "step": 1, "initial": 10}]},
            {"kind": "lineChart", "id": "trend", "title": "Amount by step", "dataset": "steps",
             "x": "step", "series": [{"column": "amount"}]},
            {"kind": "table", "id": "exact", "caption": "Exact source values", "dataset": "steps"}]},
    },
)


GUIDANCE = """
INTERACTIVE RESPONSE PRESENTATION (this /ui turn only)
Use ordinary tools and approvals to obtain real data first. This is presentation,
never a tool call. The user explicitly requested a visual presentation: compose
a useful panel and finish with readable prose followed by one final ```orsi_irui
JSON fence. Use text alone only when a panel would add no useful structure or the
user explicitly asks for plain text. Never repair UI with another model request.
Emit only the exact versioned schema below; do not invent properties or component
types. Optional properties may be omitted.
Choose elements by the information they communicate:
- For comparisons, alternatives, stages or distinct topics, group related content
  in cards. A card can contain headings and explanatory text; it needs no numbers.
  Use a grid for comparable cards, a row for related summaries or controls, and
  a column for reading order. Keep related explanations inside their card.
- Use heading-tone text to name sections, ordinary text for explanations and
  muted text for caveats. Place dividers between distinct major sections such as
  a comparison and its recommendation, not between every sentence.
- Use metrics for meaningful source values or bound summaries, tables when exact
  values matter, and line charts for meaningful ordered trends. Link displays to
  the same dataset so filtering keeps their values consistent.
- Use choice for meaningful categories, toggle for an optional subset, and range
  for a numeric ceiling. Include them when changing the subset helps the user
  explore the supplied data. These are filters, not calculators or action buttons.
- Honor requested supported elements, including cards and divider lines. For an
  explicit all-elements showcase, demonstrate all 12 kinds in a shallow layout
  using clearly labeled synthetic data if needed. Otherwise choose a useful mix;
  do not add irrelevant widgets just to fill a checklist. Qualitative explanations
  can use cards, headings, grids and dividers without inventing chart data.
- Compact means concise labels and purposeful grouping, not omitting useful
  structure. Preserve the answer's language, source values and qualifications.
Semantic rules beyond JSON Schema:
- Every node id is globally unique. Layout depth is at most six node levels,
  counting root AND leaves. Showcase kinds as siblings rather than nesting all
  kinds inside one another. Only grid has a columns property.
- Dataset cells are text, finite numbers or null. There is NO boolean dataset
  column type. Encode enabled/disabled as text or 0/1. A toggle's initial is a
  boolean, but its value is an exact text/number cell value in the referenced
  column. Every row has exactly the declared column keys and matching types.
- Controls only filter data. Choice and toggle values must occur in their column;
  choice initial is an option id or null for All. Range filters numbers <= its
  selected threshold; minimum < maximum, positive step divides the interval in
  at most 1000 steps, and initial is within the interval on an exact step.
- A metric uses a literal value OR a binding, never both. Bound metrics use the
  referenced numeric column (count can use text). Calculations belong to the app.
- Chart x is text for category axes or strictly increasing numbers for numeric
  axes. Each series references a distinct numeric column. Null y means a gap.
  Use the same source dataset for linked controls, metrics, charts and tables.
- No code, HTML, CSS, SVG, URLs, paths, actions, callbacks or expression fields.
Limits: 100KiB, 100 nodes, depth6, 10 datasets/2000 cells; tables100 rows/600 displayed
cells total; charts5 series/200 rows/1000 points total. Keep far below these ceilings
by avoiding repeated data and unnecessary nodes, while retaining useful sections.
Stay within your current output allowance. Percent values are fractions (0.25=25%).
Fallback must describe the same values for text-only clients. Do not invent data.
If illustrating a UI at the user's request, clearly label synthetic demo data.
COMPOSITION EXAMPLES (synthetic reference data, not facts for your answer):
Adapt the structure to the actual request and source language/content. Never copy
these example facts, labels or numbers into an unrelated answer. The first example
needs no dataset; the second links filters and displays. Both are complete documents.
""" + "\n".join(json.dumps(example, separators=(",", ":"), ensure_ascii=False)
                 for example in _COMPOSITION_EXAMPLES) + "\nEXACT IRUI DOCUMENT JSON SCHEMA:\n" + json.dumps(
                     IRUIDocument.model_json_schema(), separators=(",", ":"), ensure_ascii=False)
