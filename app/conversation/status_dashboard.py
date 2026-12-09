"""Read-only status projection of existing conversation and request evidence.

No provider, filesystem, tool, or credential access. Callers cache per conversation
revision and run the projection off the UI thread. Missing observations stay unknown.
"""
from __future__ import annotations

from datetime import datetime, timezone
from math import isfinite
from statistics import mean, median
import json

from app.conversation.interactive import validate_document
from app.inference.request_report import request_evidence
from app.inference.completion import CompletionMetadata

UNAVAILABLE = "Unavailable"
CACHE_HELP = ("Cached input / input tokens × 100, using only requests reporting both values. "
              "Missing cache metrics are excluded, never counted as misses.")


def get(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def number(value):
    return value if type(value) in (int, float) and 0 <= value <= 2**63 - 1 and isfinite(value) else None


def items(value):
    return value if isinstance(value, (tuple, list)) else ()


def seconds_between(start, end):
    try:
        return number((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def aggregate_conversation(conversation, *, pricing=None):
    """Project scalar measurements only; tolerate optional and legacy metadata.

    Turn outcomes own their request histories. The assistant message mirrors those
    records and must not be counted again. Provider request IDs, when present, also
    deduplicate restored histories. Terminal task metadata is not an extra request.
    """
    messages, turns = items(get(conversation, "messages")), items(get(conversation, "turns"))
    result = {"user_requests": sum(get(m, "role") == "user" for m in messages),
              "completed": 0, "failed": 0, "interrupted": 0, "unfinished": 0,
              "successful": 0, "fulfillment_unfinished": 0, "fulfillment_unknown": 0,
              "recovered": 0, "compactions": 0, "repetition_loops": 0, "task_timeouts": 0, "tool_executions": 0}
    records, covered_messages, seen_requests = [], set(), set()
    model_requests, unknown_requests, task_ms, tool_ms = 0, 0, [], []
    unmeasured_cost_stops = 0
    compaction_failures, last_compaction = [], None

    def requests(history):
        added = []
        for entry in items(history):
            try:
                meta = entry if isinstance(entry, CompletionMetadata) else CompletionMetadata.model_validate_json(
                    json.dumps(entry, allow_nan=False))
                # Local terminal placeholders are not evidence of a provider call.
                if (meta.request_metrics is None and meta.request_phase is None and meta.failure_reason is None
                        and not any(value is not None for value in meta.usage.model_dump().values())
                        and meta.finish_reason not in {"stop", "tool_calls", "length", "content_filter", "cancelled", "error", "refusal"}):
                    continue
                safe = request_evidence(meta)
                for subset, whole in (("cached_input_tokens", "input_tokens"), ("reasoning_tokens", "output_tokens")):
                    if safe[subset] is not None and safe[whole] is not None and safe[subset] > safe[whole]:
                        safe[subset] = None
            except (TypeError, ValueError, AttributeError):
                continue
            identity = safe.get("request_id")
            if identity is not None:
                if identity in seen_requests:
                    continue
                seen_requests.add(identity)
            added.append(safe)
        records.extend(added)
        return added

    for turn in turns:
        index = get(turn, "assistant_index")
        if type(index) is int:
            covered_messages.add(index)
        outcome = get(turn, "outcome")
        status = get(outcome, "status")
        status = status if isinstance(status, str) else None
        fulfillment = get(outcome, "fulfillment")
        naturally_unfinished = status == "incomplete" and fulfillment == "unfinished"
        execution_completed = status == "completed" or naturally_unfinished
        bucket = ("completed" if status == "completed" else "interrupted" if status == "cancelled"
                  else "unfinished" if naturally_unfinished or status == "action_outcome_unknown"
                  else "failed" if status in {"incomplete", "timed_out", "repeated_call", "protocol_failure_limit",
                      "semantic_correction_limit", "context_limit", "transcript_limit", "model_unavailable", "internal_failure"}
                  else "unfinished")
        result[bucket] += 1
        if naturally_unfinished:
            result["completed"] += 1
            result["fulfillment_unfinished"] += 1
        elif status == "completed":
            result["successful" if fulfillment == "verified_delivery" else "fulfillment_unknown"] += 1
        result["task_timeouts"] += status == "timed_out"
        result["repetition_loops"] += status == "repeated_call"
        # Fallback only when the outcome has no request history (older records).
        message = messages[index] if type(index) is int and 0 <= index < len(messages) else None
        history = get(outcome, "completion_history") or get(message, "completion_history")
        fallback = get(message, "completion") or get(outcome, "completion")
        if not history and fallback is not None:
            history = [fallback]
        observed = requests(history)
        count = max(number(get(outcome, "inference_requests")) or 0,
                    number(get(outcome, "model_requests")) or 0, len(observed))
        model_requests += count
        if outcome is not None and not count:
            # Legacy counters default to zero. No evidence is not proof of zero billing.
            unmeasured_cost_stops += 1
        if outcome is None:
            unknown_requests += 1  # Pending/crashed runs can have unrecorded calls.
        if execution_completed and (any((r["attempts"] or 0) > 1 or r["failure_reason"] for r in observed)
                or any((number(get(outcome, k)) or 0) > 0 for k in
                       ("output_repairs", "semantic_corrections", "protocol_failures", "compaction_failures"))):
            result["recovered"] += 1
        result["compactions"] += number(get(outcome, "context_compactions")) or 0
        failures = number(get(outcome, "compaction_failures"))
        if failures is not None:
            compaction_failures.append(failures)
        reading = get(outcome, "last_compaction")
        if reading is not None:
            last_compaction = {k: get(reading, k) for k in ("created_at", "before_tokens", "after_tokens")}
        duration = seconds_between(get(turn, "started_at"), get(turn, "ended_at"))
        if duration is not None:
            task_ms.append(duration * 1000)
        for settled in items(get(turn, "settled_calls")) or items(get(outcome, "settled_calls")):
            result["tool_executions"] += 1
            duration = number(get(get(settled, "result"), "duration_ms"))
            if duration is not None:
                tool_ms.append(duration)

    for index, message in enumerate(messages):
        if get(message, "role") != "assistant" or index in covered_messages:
            continue
        history = get(message, "completion_history")
        completion = get(message, "completion")
        observed = requests(history or ([completion] if completion is not None else ()))
        model_requests += len(observed)
        if not observed:
            unknown_requests += 1
        # Legacy text has no reliable task outcome; never infer success from it.

    model_requests += len(requests(get(conversation, "auxiliary_completions")))

    def total(field):
        values = [r[field] for r in records if r.get(field) is not None]
        return sum(values) if values else (0 if not model_requests and not unknown_requests else None)

    for field in ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens"):
        result[field] = total(field)
    totals = [r["total_tokens"] if r["total_tokens"] is not None else
              r["input_tokens"] + r["output_tokens"] for r in records
              if r["total_tokens"] is not None or r["input_tokens"] is not None and r["output_tokens"] is not None]
    result["total_tokens"] = sum(totals) if totals else (0 if not model_requests and not unknown_requests else None)
    eligible = [r for r in records if r["input_tokens"] is not None and r["cached_input_tokens"] is not None
                and r["cached_input_tokens"] <= r["input_tokens"]]
    eligible_input = sum(r["input_tokens"] for r in eligible)
    eligible_cached = sum(r["cached_input_tokens"] for r in eligible)
    assessed = result["successful"] + result["fulfillment_unfinished"]
    result.update(model_requests=model_requests, unknown_requests=unknown_requests,
        usage_requests=len(totals), cache_requests=len(eligible), request_records=len(records),
        cache_input_tokens=eligible_input, cache_cached_tokens=eligible_cached,
        cache_hit_rate=eligible_cached / eligible_input * 100 if eligible_input else None,
        uncached_input_tokens=eligible_input - eligible_cached if eligible else None,
        average_tokens=mean(totals) if totals else None,
        last_compaction=last_compaction,
        compaction_failures=sum(compaction_failures) if compaction_failures else None,
        compaction_failure_coverage=len(compaction_failures),
        provider_timeouts=sum(r["failure_reason"] == "stream_timeout" for r in records),
        context_overflows=sum(r["failure_reason"] == "provider_context_overflow" for r in records),
        retries=sum(max(0, r["attempts"] - 1) for r in records if r["attempts"] is not None)
            if any(r["attempts"] is not None for r in records) else None,
        provider_attempts=total("attempts"),
        fulfillment_rate=result["successful"] / assessed * 100 if assessed else None,
        success_rate=result["completed"] / (result["completed"] + result["failed"]) * 100
            if result["completed"] + result["failed"] else None)
    for key, field in (("duration", "duration_ms"), ("first_event", "first_event_ms"), ("first_text", "first_text_ms")):
        values = [r[field] for r in records if r[field] is not None]
        result[f"average_{key}_ms"] = mean(values) if values else None
        if key == "duration":
            result["median_duration_ms"] = median(values) if values else None
            result["model_processing_ms"] = sum(values) if values else None
    result["average_tool_ms"] = mean(tool_ms) if tool_ms else None
    result["average_task_ms"] = mean(task_ms) if task_ms else None
    result["created_at"] = get(conversation, "created_at")
    from app.inference.pricing import aggregate_costs
    result["cost"] = aggregate_costs(records, expected_requests=model_requests,
        unknown_requests=unknown_requests + unmeasured_cost_stops, catalog=pricing)
    return result


def formatted(value, *, suffix="", precision=0):
    if value is None:
        return UNAVAILABLE
    if type(value) in (int, float):
        return f"{value:,.{precision}f}{suffix}"
    return str(value)[:256]


def status_document(stats, *, model=None, provider=None, effort=None, activity="Idle", session_seconds=None,
                    context_used=None, context_limit=None, context_basis="Unavailable",
                    max_input_tokens=None, max_output_tokens=None, compaction_failure=None,
                    scope="Active runtime conversation"):
    """Use only the shipped IRUI schema: cards, choice filter, table and chart."""
    from app.inference.pricing import cost_text
    cost = stats.get("cost")
    rows = []
    def row(section, label, value, note=""):
        rows.append({"section": section, "metric": label, "value": formatted(value), "note": note})
    def metric(section, label, key, note=""):
        row(section, label, stats.get(key), note)
    def duration(section, label, key):
        value = stats.get(key)
        row(section, label, formatted(value / 1000 if value is not None else None, suffix=" s", precision=3),
            "Measured observations only; missing timings excluded.")

    row("Overview", "Active model", model)
    row("Overview", "Provider", provider)
    row("Overview", "Reasoning effort", effort)
    elapsed = seconds_between(stats.get("created_at"), datetime.now(timezone.utc).isoformat())
    row("Overview", "Conversation age", formatted(elapsed, suffix=" s", precision=1))
    row("Overview", "Application session duration", formatted(session_seconds, suffix=" s", precision=1),
        "Since this conversation service started; other metrics cover the current conversation.")
    row("Overview", "Agent activity", activity)
    for label, key in (("User requests", "user_requests"), ("Model requests (recorded)", "model_requests"),
                       ("Provider attempts", "provider_attempts"), ("Tool executions (settled receipts)", "tool_executions")):
        metric("Overview", label, key, "Model requests are SDK operations; provider attempts include reported transport retries.")
    metric("Overview", "Completed task runs", "completed", "Naturally settled runs, including runs with unfinished work.")
    metric("Overview", "Failed task runs", "failed", "Runtime failures and historical incomplete outcomes.")
    metric("Overview", "Recovered task runs", "recovered", "Naturally settled after a recorded retry, failure or runtime repair.")
    coverage = f"Complete token totals cover {stats['usage_requests']:,} of {stats['model_requests']:,} recorded model requests."
    if stats["unknown_requests"]:
        coverage += " Legacy or pending requests may be unrecorded."
    for label, key in (("Input tokens", "input_tokens"), ("Cached input tokens", "cached_input_tokens"),
                       ("Output tokens", "output_tokens"), ("Reasoning tokens", "reasoning_tokens"),
                       ("Total reported tokens", "total_tokens"), ("Average tokens per reported request", "average_tokens")):
        metric("Tokens & Cache", label, key, coverage + (" Reasoning is a subset of output; never added again." if key == "reasoning_tokens" else ""))
    metric("Tokens & Cache", "Uncached input tokens (eligible requests)", "uncached_input_tokens", CACHE_HELP)
    row("Tokens & Cache", "Cache hit rate / conversation cache efficiency",
        formatted(stats["cache_hit_rate"], suffix="%", precision=1), CACHE_HELP)
    row("Tokens & Cache", "Cache reporting coverage", f"{stats['cache_requests']:,} / {stats['model_requests']:,} requests",
        f"Eligible input: {stats['cache_input_tokens']:,}; eligible cached: {stats['cache_cached_tokens']:,}.")
    cost_note = "Model-token estimates only; excludes unmeasured image, hosted-tool, audio fees, credits and taxes. Not provider billing."
    for label, component in (("Conversation estimated token cost", "total"), ("Ordinary-input estimated cost", "ordinary_input"),
            ("Cached-input estimated cost", "cached_input"), ("Cache-write estimated cost", "cache_write"),
            ("Output estimated cost", "output"), ("Total estimated token cost", "total")):
        row("Tokens & Cache", label, cost_text(cost, component), cost_note)
    row("Tokens & Cache", "Application-session estimated cost", UNAVAILABLE, "No independent application-session usage ledger.")
    if cost:
        row("Tokens & Cache", "Cost reporting coverage", f"{cost['priced_requests']:,} / {cost['expected_requests']:,} recorded requests priced",
            f"{cost['status'].capitalize()} estimate. Unrecorded/legacy calls may be missing." if cost["unknown_requests"] else
            f"{cost['status'].capitalize()} estimate. Missing pricing, usage or billing context is excluded.")
        reasons = {"pricing_unavailable": "Pricing unavailable", "pricing_revision_unavailable": "Missing pricing revision",
            "billing_context_unavailable": "Missing effective tier/region", "usage_unavailable": "Missing token details",
            "invalid_usage": "Invalid token details", "model_unavailable": "Unknown model",
            "unsupported_usage": "Unsupported usage type", "cache_lifetime_unavailable": "Missing cache lifetime",
            "rate_unavailable": "Missing published rate"}
        if cost["unpriced_reasons"]:
            row("Tokens & Cache", "Unpriced requests", "; ".join(f"{reasons[key]}: {value:,}" for key, value in cost["unpriced_reasons"].items()),
                "Legacy requests without a recorded pricing revision are not retrospectively priced using the active model.")
    utilization = context_used / context_limit * 100 if context_used is not None and context_limit else None
    row("Context & Compaction", "Context usage", context_used, context_basis)
    row("Context & Compaction", "Context capacity", context_limit, "Configured effective backend window, when exposed.")
    if max_input_tokens is not None:
        row("Context & Compaction", "Active model input limit", max_input_tokens)
    if max_output_tokens is not None:
        row("Context & Compaction", "Active model output allowance", max_output_tokens,
            "Runtime limits may reduce the allowance for individual requests.")
    row("Context & Compaction", "Context utilization", formatted(utilization, suffix="%", precision=1), context_basis)
    row("Context & Compaction", "Remaining context budget",
        max(0, context_limit - context_used) if context_used is not None and context_limit else None, context_basis)
    metric("Context & Compaction", "Compactions", "compactions", "Committed checkpoints in recorded task outcomes.")
    last = stats["last_compaction"] or {}
    row("Context & Compaction", "Last compaction time", last.get("created_at"), "UTC checkpoint timestamp; legacy outcomes may not retain it.")
    for label, key in (("Before last compaction", "before_tokens"), ("After last compaction", "after_tokens")):
        row("Context & Compaction", label, number(last.get(key)), "Estimated input tokens from the existing compaction budget.")
    before, after = number(last.get("before_tokens")), number(last.get("after_tokens"))
    row("Context & Compaction", "Tokens reduced by last compaction",
        before - after if before is not None and after is not None else None, "Estimated input-token reduction.")
    metric("Context & Compaction", "Compaction failures", "compaction_failures",
        f"Failure counters available for {stats['compaction_failure_coverage']:,} task outcomes; older outcomes may be missing.")
    if compaction_failure is not None:
        recorded_ms = compaction_failure["timestamp_ms"]
        try:
            recorded = datetime.fromtimestamp(recorded_ms / 1000, timezone.utc).isoformat(timespec="seconds")
        except (TypeError, ValueError, OverflowError, OSError):
            recorded = None
        row("Context & Compaction", "Latest profile compaction failure", compaction_failure["failure_category"],
            "Most recent retained failure in the unlocked profile. It may belong to another conversation.")
        row("Context & Compaction", "Profile compaction failure time", recorded, "UTC diagnostic timestamp.")
        row("Context & Compaction", "Profile compaction failure trigger", compaction_failure["trigger"])
        for label, key in (("Estimated input at compaction failure", "before_tokens"),
                           ("Prior request reported input at compaction failure", "provider_input_tokens"),
                           ("Failed summary reported input", "summary_input_tokens"),
                           ("Failed summary reported output", "summary_output_tokens")):
            row("Context & Compaction", label, compaction_failure[key])
    for label, key in (("Average model request duration", "average_duration_ms"), ("Median model request duration", "median_duration_ms"),
                       ("Average time to first event", "average_first_event_ms"), ("Average time to first text", "average_first_text_ms"),
                       ("Average tool execution duration", "average_tool_ms"), ("Total model processing time", "model_processing_ms"),
                       ("Average end-to-end task duration", "average_task_ms")):
        duration("Performance", label, key)
    for label, key in (("Retries (reported transport attempts)", "retries"), ("Provider timeouts", "provider_timeouts"),
                       ("Timed-out tasks", "task_timeouts")):
        metric("Performance", label, key)
    metric("Reliability", "Successful tasks", "successful", "All tracked output files have publication receipts.")
    metric("Reliability", "Fulfillment unknown", "fulfillment_unknown", "Settled runs without sufficient fulfillment evidence, including older completions.")
    metric("Reliability", "Unfinished / paused tasks", "unfinished", "Known unfinished assignments and paused runs.")
    metric("Reliability", "Interrupted tasks", "interrupted", "Runs cancelled by the user or runtime.")
    for label, key in (("Retries", "retries"), ("Provider context-overflow events", "context_overflows"),
                       ("Compaction failures", "compaction_failures"), ("Repetition-loop stops", "repetition_loops")):
        metric("Reliability", label, key)
    row("Reliability", "Execution success rate", formatted(stats["success_rate"], suffix="%", precision=1),
        "Completed runs divided by completed and failed runs.")
    row("Reliability", "Task success rate", formatted(stats["fulfillment_rate"], suffix="%", precision=1),
        "Verified deliveries divided by verified deliveries and known unfinished assignments. Covers tasks with measured fulfillment.")

    summary = []
    for identity, label, value in (("tokens", "Reported tokens", formatted(stats["total_tokens"])),
            ("cache", "Cache hit rate", formatted(stats["cache_hit_rate"], suffix="%", precision=1)),
            ("cost", "Estimated token cost", cost_text(cost)),
            ("context", "Context usage", formatted(utilization, suffix="%", precision=1)),
            ("success", "Task success rate", formatted(stats["fulfillment_rate"], suffix="%", precision=1))):
        summary.append({"kind": "card", "id": f"card_{identity}", "children": [
            {"kind": "metric", "id": identity, "label": label, "value": value}]})
    sections = ("Overview", "Tokens & Cache", "Context & Compaction", "Performance", "Reliability")
    return validate_document({"version": "irui/0.1", "title": "O.R.S.I. Status",
        "fallbackText": "Current-conversation runtime status. Local snapshot; no model request. " + coverage,
        "datasets": [{"id": "status", "columns": [
            {"key": key, "label": label, "type": "text"} for key, label in
            (("section", "Section"), ("metric", "Metric"), ("value", "Value"), ("note", "Details"))], "rows": rows},
            {"id": "tokens", "columns": [{"key": "kind", "label": "Token category", "type": "text"},
                {"key": "count", "label": "Reported tokens", "type": "number"}], "rows": [
                    {"kind": label, "count": stats[key]} for label, key in
                    (("Input", "input_tokens"), ("Cached input (subset)", "cached_input_tokens"),
                     ("Output", "output_tokens"), ("Reasoning (subset)", "reasoning_tokens"))]}],
        "root": {"kind": "column", "id": "root", "children": [
            {"kind": "text", "id": "scope", "text": scope + " · Local snapshot · Refresh uses no tokens", "tone": "muted"},
            {"kind": "grid", "id": "summary", "columns": 3, "children": summary},
            {"kind": "choice", "id": "section", "label": "Section", "dataset": "status", "column": "section",
                "initial": "overview", "options": [{"id": identity, "label": value, "value": value}
                    for identity, value in zip(("overview", "tokens", "context", "performance", "reliability"), sections)]},
            {"kind": "table", "id": "details", "dataset": "status", "caption": "Runtime measurements and availability"},
            {"kind": "lineChart", "id": "breakdown", "dataset": "tokens", "x": "kind", "series": [{"column": "count"}],
                "title": "Reported token counts (subsets overlap; do not add columns)"},
            {"kind": "text", "id": "coverage", "text": coverage + " Application-session usage and historical totals are unavailable.", "tone": "muted"}]}})
