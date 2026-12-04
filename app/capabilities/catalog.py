from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from app.capabilities.application_launch import ApplicationLaunchCapability
from app.capabilities.project_verification import ProjectVerifyCapability, ProjectInspectCapability
from app.capabilities.shell_run import ShellRunCapability
from app.capabilities.contracts import Capability
from app.capabilities.filesystem_copy import FilesystemCopyCapability
from app.capabilities.filesystem_find import FilesystemFindCapability
from app.capabilities.filesystem_list import FilesystemListCapability
from app.capabilities.filesystem_mkdir import FilesystemMkdirCapability
from app.capabilities.filesystem_move import FilesystemMoveCapability
from app.capabilities.filesystem_read_text import FilesystemReadTextCapability
from app.capabilities.filesystem_search import FilesystemSearchCapability
from app.capabilities.filesystem_stat import FilesystemStatCapability
from app.capabilities.filesystem_trash import FilesystemTrashCapability
from app.capabilities.filesystem_write_text import FilesystemWriteTextCapability
from app.capabilities.filesystem_edit_text import FilesystemEditTextCapability
from app.capabilities.registry import CapabilityRegistration, CapabilityRegistry
from app.security.write_policy import HostWritePolicy
from app.settings.agent import AgentFeatureConfig
from app.capabilities.web import WebSearchCapability, WebReadCapability


CapabilityFactory = Callable[[], Capability]


def build_builtin_registry(
    config: AgentFeatureConfig,
    *,
    application_root: Path,
    state_directory: Path,
    protected_roots: tuple[Path, ...] = (),
    web_access=None,
    provider_models_access=None,
    workspace=None,
    deployment=None,
) -> CapabilityRegistry:
    """Construct the one production catalog of enabled built-in capabilities."""
    if not isinstance(config, AgentFeatureConfig):
        raise TypeError("The capability catalog requires an AgentFeatureConfig.")

    factories: list[tuple[bool, CapabilityFactory]] = [
        (config.filesystem_stat_enabled, FilesystemStatCapability),
        (config.filesystem_find_enabled, FilesystemFindCapability),
        (config.filesystem_list_enabled, FilesystemListCapability),
        (config.filesystem_read_text_enabled, FilesystemReadTextCapability),
        (config.filesystem_search_enabled, FilesystemSearchCapability),
        (config.general_execution_enabled and config.application_launch_enabled, ApplicationLaunchCapability),
        (config.general_execution_enabled and config.project_verify_enabled, lambda: ProjectVerifyCapability(state_directory)),
        (config.general_execution_enabled and config.project_inspect_enabled, lambda: ProjectInspectCapability(state_directory)),
        (config.general_execution_enabled and config.shell_run_enabled, ShellRunCapability),
    ]
    if provider_models_access is not None:
        from app.capabilities.provider_models import ProviderModelsCapability
        factories.append((True, lambda: ProviderModelsCapability(provider_models_access)))
    if config.web_search_enabled:
        if web_access is None:
            raise ValueError("Web tools require a cloud-mode and preference binding.")
        factories.extend(((True, lambda: WebSearchCapability(web_access)),
                          (True, lambda: WebReadCapability(web_access))))
    write_flags = (
        config.filesystem_mkdir_enabled,
        config.filesystem_write_text_enabled,
        config.filesystem_edit_text_enabled,
        config.filesystem_copy_enabled,
        config.filesystem_move_enabled,
        config.filesystem_trash_enabled,
    )
    if any(write_flags):
        write_policy = HostWritePolicy(application_root, (state_directory, *protected_roots),
                                       workspace_root=workspace.root if workspace is not None else None,
                                       allow_full_local=config.full_local_write_enabled)
        factories.extend(
            (
                (config.filesystem_mkdir_enabled, lambda: FilesystemMkdirCapability(write_policy)),
                (config.filesystem_edit_text_enabled, lambda: FilesystemEditTextCapability(write_policy)),
                (
                    config.filesystem_write_text_enabled,
                    lambda: FilesystemWriteTextCapability(write_policy),
                ),
                (
                    config.filesystem_copy_enabled,
                    lambda: FilesystemCopyCapability(write_policy),
                ),
                (
                    config.filesystem_move_enabled,
                    lambda: FilesystemMoveCapability(write_policy),
                ),
                (
                    config.filesystem_trash_enabled,
                    lambda: FilesystemTrashCapability(write_policy),
                ),
            )
        )
    registrations = []
    for enabled, factory in factories:
        if enabled:
            capability = factory()
            if workspace is not None:
                capability.workspace = workspace
            registrations.append(CapabilityRegistration(capability, enabled=True, model_visible=True))
    if deployment is not None and config.deployment_enabled:
        from app.capabilities.deploy import DEPLOY_OPERATIONS, DeploymentCapability
        registrations.extend(CapabilityRegistration(DeploymentCapability(deployment, operation),
                            enabled=True, model_visible=True) for operation in DEPLOY_OPERATIONS)
    return CapabilityRegistry(registrations)
