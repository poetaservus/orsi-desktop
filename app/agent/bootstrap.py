from __future__ import annotations

from pathlib import Path
import sys

from app.agent.runtime import AgentRuntime
from app.orchestration.store import RunStore
from app.state.storage import JsonStore
from app.capabilities.catalog import build_builtin_registry
from app.execution.audit import (
    CapabilityCrashJournal,
    JournaledCapabilityExecutor,
)
from app.execution.executor import CapabilityExecutor
from app.security.host_access import HostAccessPolicy, HostReadScope
from app.security.default_permissions import build_default_permission_gate
from app.security.permissions import ApprovalManager
from app.inference.engine import InferenceEngine
from app.settings.agent import AgentFeatureConfig
from app.settings.web import WebSearchSettings
from app.capabilities.web import WebAccess
from app.capabilities.provider_models import ProviderModelsAccess


class AgentBootstrapError(RuntimeError):
    pass


def build_agent_runtime(
    inference: InferenceEngine,
    *,
    config: AgentFeatureConfig,
    portable_root: Path,
    state_directory: Path,
    host_access_policy: HostAccessPolicy | None = None,
    journal_path=None,
    task_scope_roots: tuple[Path, ...] = (),
    task_environment: dict[str, str] | None = None,
    web_settings: WebSearchSettings | None = None,
    workspace=None,
    deployment=None,
) -> AgentRuntime | None:
    """Compose the enabled tool catalog, deterministic policy, and agent loop."""
    if not isinstance(config, AgentFeatureConfig):
        raise TypeError("Agent bootstrap requires an AgentFeatureConfig.")
    if not config.filesystem_stat_enabled:
        return None
    if not isinstance(inference, InferenceEngine):
        raise TypeError("Agent bootstrap requires an InferenceEngine.")
    if not isinstance(portable_root, Path) or not isinstance(state_directory, Path):
        raise TypeError("Agent bootstrap paths must be pathlib.Path values.")
    try:
        root = portable_root.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise AgentBootstrapError(
            "The portable root could not be resolved safely."
        ) from exc
    if not root.is_dir():
        raise AgentBootstrapError("The portable root is not an accessible directory.")

    policy = host_access_policy or HostAccessPolicy.portable_root(root)
    if not isinstance(policy, HostAccessPolicy):
        raise TypeError("Agent bootstrap requires a HostAccessPolicy.")
    if policy.application_root != root:
        raise AgentBootstrapError(
            "The host-access policy does not match the portable application root."
        )
    expects_full_local = config.full_local_read_enabled
    is_full_local = policy.read_scope == HostReadScope.FULL_LOCAL
    if expects_full_local != is_full_local:
        raise AgentBootstrapError(
            "Full local read configuration and acknowledged authority do not match."
        )
    try:
        permission_roots = policy.permission_roots()
    except (OSError, RuntimeError, ValueError) as exc:
        raise AgentBootstrapError(
            "The enabled host-read permission roots could not be resolved safely."
        ) from exc

    registry = build_builtin_registry(
        config,
        application_root=root,
        state_directory=state_directory,
        **({"workspace": workspace} if workspace is not None else {}),
        **({"deployment": deployment} if deployment is not None else {}),
        web_access=(WebAccess(inference, web_settings or WebSearchSettings()) if config.web_search_enabled else None),
        provider_models_access=(ProviderModelsAccess(inference)
            if getattr(getattr(inference, "cloud", inference), "model_discovery", None) is not None else None),
        **({"protected_roots": policy.protected_roots} if policy.protected_roots else {}),
    )
    permission_gate = build_default_permission_gate(config, policy, permission_roots,
                                                    **({"deployment_enabled": True} if deployment is not None else {}))
    journal = CapabilityCrashJournal(
        journal_path if journal_path is not None else state_directory / "capability_journal_v1.json"
    )
    # Restore outcome evidence before applying any explicit retention/reset policy.
    # Uncertain outcomes pause further changes until explicit review; chat and
    # permitted reads remain available to help inspect the interrupted operation.
    executor = JournaledCapabilityExecutor(CapabilityExecutor(permission_gate=permission_gate), journal)
    run_directory = (journal_path.parent if journal_path is not None else state_directory) / "runs_v2"
    environment = {"desktop": str(Path.home() / "Desktop"), "application_root": str(root),
                   **(task_environment or {})}
    if workspace is not None:
        environment["workspace_root"] = str(workspace.root)
    python = root / "runtime/python/python.exe"
    development_python = root / "runtime/development-tools/python/python.exe"
    if development_python.is_file():
        environment["application_python_executable"] = str(python)
        python = development_python
        if (root / "runtime/development-tools/virtualenv/virtualenv/__main__.py").is_file():
            environment["python_environment_module"] = "app.portable.python_environment"
    if not python.is_file() and Path(sys.executable).name.lower().startswith("python"):
        python = Path(sys.executable)
        console = python.with_name("python.exe")
        if console.is_file():
            python = console
    if python.is_file():
        environment["python_executable"] = str(python.resolve(strict=True))
    runtime = AgentRuntime(
        run_store_factory=lambda identity: RunStore(JsonStore(run_directory / (identity + ".json")), lock_path=state_directory / "run_leases_v2" / (identity + ".lock")),
        scope_roots=task_scope_roots, host_environment=environment,
        model=inference, registry=registry, permission_gate=permission_gate,
        approval_manager=ApprovalManager(), executor=executor, limits=config.runtime_limits,
        context_recovery_enabled=config.context_recovery_enabled,
        conversation_context_enabled=config.conversation_context_enabled,
        auto_compaction=config.auto_compaction,
    )
    if hasattr(run_directory, "session"):
        run_directory.session.register(stop=runtime.shutdown, clear=runtime.clear_task_cache)
    return runtime
