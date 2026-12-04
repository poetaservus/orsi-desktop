"""Deployment requests contain only profile names, options and opaque plan IDs."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.capabilities.contracts import Capability, CapabilityErrorCode, CapabilityExecutionError, ExecutionIsolation, PermissionClass
from app.deployment.ftps import DeploymentError
from app.deployment.profiles import NAME
from app.runtime.cancellation import TaskCancelled


class ProfileArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    profile: str = Field(pattern=NAME)


class PreviewArguments(ProfileArguments):
    operation: Literal["publish", "rollback"] = "publish"
    delete: bool = False


class PlanArguments(ProfileArguments):
    plan_id: str = Field(pattern=r"^[a-f0-9]{64}$")


class StatusArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    profile: str | None = Field(default=None, pattern=NAME)


DEPLOY_OPERATIONS = {
    "preview": (PreviewArguments, PermissionClass.READ,
                "Dry-run an FTPS website deployment or rollback. Returns changes and a plan_id. "
                "Use delete=true only if the user requests removal and the profile permits it."),
    "publish": (PlanArguments, PermissionClass.WRITE,
                "Publish a website using its deploy.preview plan_id. Follows Tool execution approval."),
    "verify": (ProfileArguments, PermissionClass.READ,
               "Verify a configured website's private FTPS connection, deployed checksums and optional public HTTPS URL."),
    "rollback": (PlanArguments, PermissionClass.WRITE,
                 "Restore a checked backup using a deploy.preview plan_id with operation=rollback. Follows Tool execution approval."),
    "status": (StatusArguments, PermissionClass.READ,
               "Check saved website publishing destinations before inspecting project files or asking about hosting. "
               "Omit profile to list saved destinations or get private setup instructions."),
}


class DeploymentCapability(Capability):
    execution_isolation = ExecutionIsolation.IN_PROCESS_COOPERATIVE
    timeout_seconds = 300

    def __init__(self, service, operation):
        self.service = service
        self.operation = operation
        self.name = "deploy." + operation
        self.arguments_model, self.permission, self.description = DEPLOY_OPERATIONS[operation]
        self.requires_exact_approval = self.permission is PermissionClass.WRITE

    @property
    def available(self):
        return self.operation == "status" or self.service.configured

    def permission_resource(self, arguments, context):
        if self.permission is PermissionClass.WRITE:
            return self._safe(lambda: self.service.source(self.service.profile(arguments.profile)))
        return None

    def approval_details(self, arguments, context):
        if self.permission is PermissionClass.WRITE:
            return self._safe(lambda: self.service.approval(
                arguments.profile, arguments.plan_id, self.operation, context))
        return None, None

    def execute(self, arguments, context):
        return self._safe(lambda: self._execute(arguments, context))

    def _execute(self, arguments, context):
        profile = arguments.profile
        if self.operation == "status":
            return self.service.status(profile)
        if self.operation == "verify":
            return self.service.verify(profile, context)
        if self.operation == "preview":
            return self.service.preview(profile, arguments.operation, arguments.delete, context)
        return self.service.apply(profile, arguments.plan_id, self.operation, context)

    @staticmethod
    def _safe(action):
        # Do not hand vault, parser, HTTP or FTP exceptions to the generic
        # executor logger. Only controlled diagnostics cross this boundary.
        try:
            return action()
        except TaskCancelled:
            raise
        except DeploymentError as exc:
            raise CapabilityExecutionError(CapabilityErrorCode.INACCESSIBLE, str(exc)) from None
        except Exception:
            raise CapabilityExecutionError(CapabilityErrorCode.INACCESSIBLE,
                "Could not access the protected deployment profile, credentials or snapshot. Check local deployment setup.") from None
