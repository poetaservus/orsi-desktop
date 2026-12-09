"""Content-free request evidence for a stopped response, never a replay transcript."""
import json
from typing import get_args

from app.inference.completion import CompletionMetadata, ResponseFailureReason, UnverifiedClaim
from app.inference.openai_metrics import safe_metrics_event

_FINISHES = {"stop", "tool_calls", "length", "content_filter", "cancelled", "error", "refusal",
             "agent_task_unfinished", "agent_recovery_stop", "agent_budget_limit"}
_FAILURES = set(get_args(ResponseFailureReason))
_STOPS = {"repeated_call", "semantic_correction_limit", "incomplete", "cancelled", "timed_out",
          "step_limit", "capability_call_limit", "protocol_failure_limit", "model_request_limit",
          "approval_required", "transcript_limit", "context_limit", "model_unavailable", "internal_failure",
          "action_outcome_unknown"}
_CLAIMS = set(get_args(UnverifiedClaim))


def _label(value, allowed):
    return value if isinstance(value, str) and value in allowed else None


def request_evidence(completion: CompletionMetadata):
    metrics = completion.request_metrics
    safe = safe_metrics_event({**(metrics.model_dump(warnings=False) if metrics is not None else {}),
                               **completion.usage.model_dump(warnings=False)})
    safe.pop("event")
    safe.update(finish_reason=_label(completion.finish_reason, _FINISHES),
                failure_reason=_label(completion.failure_reason, _FAILURES),
                local_stop_reason=_label(completion.local_stop_reason, _STOPS),
                observed_function_call=completion.observed_function_call if type(completion.observed_function_call) is bool else None)
    if metrics is None:
        safe["request_phase"] = _label(completion.request_phase, {"reply", "completion_review", "image_generation", "context_compaction"}) or "unknown"
    claims = completion.unverified_claims
    safe["unverified_claims"] = list(dict.fromkeys(value for value in claims[:len(_CLAIMS)]
        if isinstance(value, str) and value in _CLAIMS)) if isinstance(claims, (tuple, list)) else []
    used, allowance = safe["output_tokens"], safe["effective_output_tokens"]
    safe["output_limit_below_sent_allowance"] = (used < allowance if safe["failure_reason"] == "output_limit"
        and used is not None and allowance is not None else None)
    return safe


def request_report(completion: CompletionMetadata, history=()):
    # Only fixed labels, local correlation ids and numeric measurements. Never
    # accept text, paths, provider ids, replay objects, arguments or exceptions.
    records = [request_evidence(item) for item in history]
    totals = {field: sum(r[field] for r in records) if records and all(r[field] is not None for r in records) else None
              for field in ("input_tokens", "output_tokens", "total_tokens")}
    summary = request_evidence(completion)
    final = next((record for record in reversed(records)
                  if summary["request_id"] is not None and record["request_id"] == summary["request_id"]), None)
    if final is None:
        final = dict(summary, local_stop_reason=None, unverified_claims=[])
        if final["finish_reason"] in {"agent_task_unfinished", "agent_recovery_stop", "agent_budget_limit"}:
            final["finish_reason"] = None  # The original provider finish may be absent from older records.
    return json.dumps({"schema": "orsi.request-report.v2", "history_available": bool(records),
                       "recorded_requests": len(records) if records else None,
                       "reported_usage_sum": totals, "final": final,
                       "turn": {key: summary[key] for key in ("local_stop_reason", "unverified_claims")},
                       "requests": records}, indent=2, allow_nan=False)
