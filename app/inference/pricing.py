"""Pure USD token estimates. No credentials, provider calls or storage."""
from datetime import date
from decimal import Decimal, localcontext

from app.settings.pricing import PricingCatalog

COMPONENTS = ("ordinary_input", "cached_input", "cache_write", "output")


def request_cost(record, catalog: PricingCatalog | None):
    """Return a complete per-request estimate, or a fixed unpriced reason.

    Partial requests are excluded from the priced subtotal rather than silently
    filling missing input/cache/model context with zero or today's selected model.
    """
    if not isinstance(record, dict):
        return None, "invalid_usage"
    if catalog is None:
        return None, "pricing_unavailable"
    version = catalog.find(record.get("pricing_revision"))
    if version is None:
        return None, "pricing_revision_unavailable"
    if not isinstance(record.get("request_phase"), str) or record["request_phase"] not in {"reply", "completion_review", "context_compaction"}:
        return None, "unsupported_usage"
    echoed, requested = record.get("echoed_model"), record.get("model")
    identity = echoed or requested
    model = version.for_model(identity)
    if model is None:
        return None, "model_unavailable"
    timestamp = record.get("timestamp_ms")
    if model.published_through is not None:
        last_day = (model.published_through - date(1970, 1, 1)).days
        if type(timestamp) is not int or not 0 <= timestamp // 86_400_000 <= last_day:
            return None, "rate_unavailable"
    tier_name = record.get("service_tier")
    tier = model.tiers.get(tier_name) if isinstance(tier_name, str) else None
    regional = record.get("regional_processing")
    if tier is None or type(regional) is not bool:
        return None, "billing_context_unavailable"
    promotion = model.ultrafast_promotion
    if tier_name == "ultrafast" and promotion is not None:
        if type(timestamp) is not int or timestamp < 0:
            return None, "billing_context_unavailable"
        if timestamp < round(promotion.ends_at.timestamp() * 1000):
            tier = promotion.multiplier
    values = [record.get(key) for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens")]
    if values[2] is None and model.write_30m is None and model.write_12h is None:
        values[2] = 0  # These models have no separate cache-write tariff.
    if any(type(value) is not int or not 0 <= value <= 2**63 - 1 for value in values):
        return None, "usage_unavailable"
    inputs, reads, writes, output = values
    if reads + writes > inputs:
        return None, "invalid_usage"
    ttl = record.get("cache_ttl")
    if writes and (not isinstance(ttl, str) or ttl not in {"30m", "12h"}):
        return None, "cache_lifetime_unavailable"
    write_rate = model.write_12h if ttl == "12h" else model.write_30m
    if (reads and model.cached_input is None or writes and write_rate is None
            or inputs > version.long_context_above and model.long_context == "unpublished"):
        return None, "rate_unavailable"
    # Covers admitted integer counts, bounded rates/multipliers and their sums.
    with localcontext() as context:
        context.prec = 128
        long = model.long_context == "scaled" and inputs > version.long_context_above
        common = tier * (version.regional_multiplier if regional else Decimal(1)) / 1000000
        input_factor = common * (version.long_input_multiplier if long else 1)
        output_factor = common * (version.long_output_multiplier if long else 1)
        amounts = dict(zip(COMPONENTS, (
            (inputs - reads - writes) * model.input * input_factor,
            reads * (model.cached_input or 0) * input_factor,
            writes * (write_rate or 0) * input_factor,
            output * model.output * output_factor)))
        amounts["total"] = sum(amounts.values(), Decimal(0))
    return amounts, None


def aggregate_costs(records, *, expected_requests, unknown_requests, catalog):
    with localcontext() as context:
        context.prec = 128
        amounts = {key: Decimal(0) for key in (*COMPONENTS, "total")}
        priced, reasons = 0, {}
        for record in records:
            cost, reason = request_cost(record, catalog)
            if cost is None:
                reasons[reason] = reasons.get(reason, 0) + 1
            else:
                priced += 1
                for key in amounts:
                    amounts[key] += cost[key]
    expected = max(expected_requests, len(records))
    complete = priced == expected and not unknown_requests
    # An empty conversation is a known zero; missing records are not zero spend.
    status = "complete" if complete else "partial" if priced else "unavailable"
    return {"status": status, "priced_requests": priced, "expected_requests": expected,
        "unknown_requests": unknown_requests, "unpriced_reasons": reasons,
        "amounts": {key: str(value) for key, value in amounts.items()} if priced or complete else None,
        "catalog_available": catalog is not None}


def cost_text(cost, component="total"):
    if not cost or cost["amounts"] is None:
        return "Pricing unavailable." if not cost or not cost["catalog_available"] else "Cost unavailable."
    value = Decimal(cost["amounts"][component])
    with localcontext() as context:
        context.prec = 128
        shown = f"${value:,.2f}"
    return shown + (" (partial)" if cost["status"] == "partial" else "")
