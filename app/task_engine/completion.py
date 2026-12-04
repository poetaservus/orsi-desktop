"""One deterministic coverage evaluator, shared by live and reopened tasks."""
from app.task_engine.contracts import Completion, ProgressView, TERMINAL


def evaluate(snapshot):
    targets = {target.target_id: target for target in snapshot.targets}
    coverage = {entry.requirement_id: entry for entry in snapshot.coverage}
    missing, unsaved = [], set()
    for requirement in snapshot.spec.requirements:
        target = targets[requirement.target_id]
        entry = coverage[requirement.requirement_id]
        items = getattr(entry, requirement.evidence) if entry.revision == target.revision else ()
        count = len(set(requirement.items) - set(items))
        if count:
            missing.append((requirement.requirement_id, count))
        if requirement.save_required and target.saved_revision != target.revision:
            unsaved.add(target.target_id)
    pending = sum(record.status != "settled" for record in snapshot.operations) + len(snapshot.staged_sources)
    in_flight = any(record.status == "dispatched" for record in snapshot.operations)
    eligible = snapshot.state not in TERMINAL or snapshot.state == "complete"
    return Completion(ready=eligible and not missing and not unsaved and not pending,
                      missing=tuple(missing), unsaved_targets=tuple(sorted(unsaved)), in_flight=in_flight,
                      pending_operations=pending)


def progress(snapshot):
    result = evaluate(snapshot)
    total = sum(len(requirement.items) for requirement in snapshot.spec.requirements)
    return ProgressView(state=snapshot.state, reason=snapshot.reason,
                        completed_items=total - sum(count for _, count in result.missing), total_items=total,
                        elapsed_seconds=snapshot.elapsed_seconds, model_requests=snapshot.model_requests,
                        operations=len(snapshot.operations))
