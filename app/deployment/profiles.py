"""Trusted deployment configuration and separate encrypted login records."""
from __future__ import annotations

import json
import re
from hashlib import sha256
from pathlib import PureWindowsPath
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.vault.types import Domain, RecordWrite


NAME = r"^[a-z][a-z0-9_-]{0,47}$"
PREFIX = "website-deployment/v1/"
MAX_FILES = 256
MAX_BYTES = 64 * 1024 * 1024
_HOST = re.compile(r"(?=.{1,253}$)[a-zA-Z0-9](?:[a-zA-Z0-9.-]*[a-zA-Z0-9])?")
_PART = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_., -]{0,95}|\.well-known)")


class DeploymentLoginError(ValueError):
    """Fixed validation feedback for private setup."""


def relative_path(value):
    if len(value) > 180 or any(
        not _PART.fullmatch(part) or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
        for part in value.split("/")
    ):
        raise ValueError("Use a safe relative deployment path.")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


class DeploymentProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)
    name: str = Field(pattern=NAME)
    source: str
    source_scope: Literal["workspace", "desktop"] = "workspace"
    protocol: Literal["ftps-explicit"] = "ftps-explicit"
    host: str
    port: int = Field(default=21, ge=1, le=65535)
    remote_root: str
    public_url: str | None = Field(default=None, max_length=512)
    credential_ref: str = Field(pattern=NAME)
    certificate_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    backup: Literal["required", "off"] = "required"
    allow_delete: bool = False

    _source = field_validator("source")(relative_path)

    @field_validator("remote_root")
    @classmethod
    def valid_root(cls, value):
        if not value.startswith("/"):
            raise ValueError("Use an absolute FTP path within the hosting account.")
        if value != "/":
            relative_path(value[1:])
        return value

    @field_validator("host")
    @classmethod
    def valid_host(cls, value):
        if not _HOST.fullmatch(value) or ".." in value:
            raise ValueError("Use a hostname without a scheme or login.")
        return value.lower()

    @field_validator("public_url")
    @classmethod
    def valid_url(cls, value):
        if value is not None:
            url = urlsplit(value)
            if (url.scheme != "https" or not _HOST.fullmatch(url.hostname or "")
                    or url.username is not None or url.password is not None
                    or url.port not in (None, 443) or url.query or url.fragment
                    or "\\" in value or any(ord(char) <= 32 or ord(char) >= 127 for char in value)):
                raise ValueError("Use a public HTTPS URL without credentials, query or fragment.")
        return value

    @property
    def target(self):
        return f"{self.host}:{self.port}{self.remote_root}"

    @property
    def login_record(self):
        # Bind a login to its transport identity even if a reference is reused.
        target = sha256(canonical([self.host, self.port, self.certificate_sha256])).hexdigest()
        return f"{PREFIX}logins/{self.credential_ref}/{target}"


class DeploymentVault:
    @staticmethod
    def eligible(session, application_root):
        workspace = application_root / "workspace"
        return (session is not None and session.encrypted
                and not session.protected_roots[0].is_relative_to(workspace))

    def __init__(self, session, application_root):
        if not self.eligible(session, application_root):
            raise ValueError("Website deployment requires an encrypted profile outside the workspace.")
        self.session = session

    def names(self):
        prefix = PREFIX + "profiles/"
        with self.session.operation() as vault:
            return tuple(path[len(prefix):] for path in vault.list_paths(domain=Domain.CREDENTIAL)
                         if path.startswith(prefix) and re.fullmatch(NAME, path[len(prefix):]))

    def profile(self, name):
        with self.session.operation() as vault:
            profile = DeploymentProfile.model_validate_json(
                vault.read(PREFIX + "profiles/" + name, domain=Domain.CREDENTIAL))
        if profile.name != name:
            raise ValueError("Deployment profile identity mismatch.")
        return profile

    def login(self, profile):
        with self.session.operation() as vault:
            username, password, _ = json.loads(vault.read(profile.login_record, domain=Domain.CREDENTIAL))
            return username, password

    def account(self, profile):
        with self.session.operation() as vault:
            _, _, account = json.loads(vault.read(profile.login_record, domain=Domain.CREDENTIAL))
            return account

    def website_login(self, profile):
        path = PREFIX + "website-logins/" + profile.name
        with self.session.operation() as vault:
            if not profile.public_url or path not in vault.list_paths(domain=Domain.CREDENTIAL):
                return None
            saved = json.loads(vault.read(path, domain=Domain.CREDENTIAL))
        if saved and saved[0] == profile.public_url:
            return tuple(saved[1:])
        return None

    @staticmethod
    def _valid_login(values):
        return all(value and len(value.encode("utf-8")) <= 1024 and all(ord(c) >= 32 for c in value)
                   for value in values)

    def configure(self, profile, username, password, *, website_login=None):
        keep_ftp = username is None and password is None
        if not keep_ftp and not self._valid_login((username, password)):
            raise DeploymentLoginError("Enter a valid FTP username and password.")
        if website_login and (not profile.public_url or not self._valid_login(website_login) or ":" in website_login[0]):
            raise DeploymentLoginError("Enter a website HTTPS URL and valid website login. The website username cannot contain a colon.")
        with self.session.operation() as vault:
            paths = vault.list_paths(domain=Domain.CREDENTIAL)
            records = [RecordWrite(PREFIX + "profiles/" + profile.name, profile.model_dump_json().encode())]
            if keep_ftp:
                if profile.login_record not in paths:
                    raise DeploymentLoginError("Enter the FTP username and password for this server.")
            else:
                account = uuid4().hex
                if profile.login_record in paths:
                    old_username, _, old_account = json.loads(vault.read(profile.login_record, domain=Domain.CREDENTIAL))
                    if username == old_username:
                        account = old_account
                records.append(RecordWrite(profile.login_record, canonical([username, password, account])))
            if website_login is not None:
                records.append(RecordWrite(PREFIX + "website-logins/" + profile.name,
                                           canonical([profile.public_url, *website_login] if website_login else None)))
            vault.write_batch(tuple(records), domain=Domain.CREDENTIAL)

    def state(self, profile):
        path = PREFIX + "state/" + profile.name
        with self.session.operation() as vault:
            return json.loads(vault.read(path)) if path in vault.list_paths() else {}

    def save(self, profile, state, backup=None):
        path = PREFIX + "state/" + profile.name
        with self.session.operation() as vault:
            if backup is None:
                vault.put(path, canonical(state))
            else:
                vault.write_batch((RecordWrite(path, canonical(state)), RecordWrite(path + "/backup", backup)))

    def backup(self, profile):
        with self.session.operation() as vault:
            return vault.read(PREFIX + "state/" + profile.name + "/backup")
