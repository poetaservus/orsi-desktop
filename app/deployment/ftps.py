"""Explicit FTPS transport with private, certificate-bound data connections."""
from __future__ import annotations

from base64 import b64encode
from contextlib import contextmanager
from ftplib import FTP, Error as FTPError, all_errors
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
import re
import socket
from threading import Event, Thread
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4

from app.deployment.profiles import relative_path

try:
    import ssl
    from ftplib import FTP_TLS
    from urllib.request import HTTPSHandler
except ImportError:
    ssl = None
    FTP_TLS = FTP


class DeploymentError(RuntimeError):
    """Only fixed, user-facing diagnostic text may cross the tool boundary."""


def tls_context():
    if ssl is None:
        raise DeploymentError("The bundled Python TLS support is missing. Repair or replace the portable runtime.")
    # SSLContext avoids the environment-driven SSLKEYLOGFILE behavior of
    # create_default_context. A TLS key log could expose deployment credentials.
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_default_certs()
    return tls


class SecureFTP(FTP_TLS):
    data_socket = None

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is not None:
            self.close()
        else:
            super().__exit__(exc_type, exc, traceback)

    def auth(self):
        response = self.voidcmd("AUTH TLS")
        self.sock = self.context.wrap_socket(self.sock, server_hostname=self.host,
                                             do_handshake_on_connect=False)
        self.sock.do_handshake()
        self.file = self.sock.makefile(mode="r", encoding=self.encoding)
        return response

    def ntransfercmd(self, cmd, rest=None):
        if not self._prot_p or not isinstance(self.sock, ssl.SSLSocket):
            raise DeploymentError("FTP data protection was not negotiated.")
        control = self.sock
        connection, size = FTP.ntransfercmd(self, cmd, rest)
        try:
            data = self.context.wrap_socket(connection, server_hostname=self.host, session=control.session,
                                            do_handshake_on_connect=False)
        except BaseException:
            connection.close()
            raise
        self.data_socket = data
        try:
            data.do_handshake()
            certificate = data.getpeercert(binary_form=True)
            if not certificate or certificate != control.getpeercert(binary_form=True):
                raise DeploymentError("The FTPS control and data certificates differ.")
        except BaseException:
            data.close()
            raise
        return data, size


@contextmanager
def _interrupt_on_cancel(ftp, cancellation):
    done = Event()

    def interrupt():
        while not done.wait(0.02):
            if cancellation.is_cancelled:
                for connection in (ftp.sock, getattr(ftp, "data_socket", None)):
                    if isinstance(connection, socket.socket):
                        try:
                            socket.socket.shutdown(connection, socket.SHUT_RDWR)
                        except OSError:
                            pass
                        # On Windows shutdown alone does not wake a timed read.
                        # Detach so the FTP control makefile cannot defer close.
                        descriptor = socket.socket.detach(connection)
                        if descriptor >= 0:
                            try:
                                socket.close(descriptor)
                            except OSError:
                                pass

    worker = Thread(target=interrupt, name="orsi-ftps-cancellation", daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join()


@contextmanager
def connect(profile, login, cancellation):
    tls = tls_context()
    stage = "connect"
    try:
        ftp = SecureFTP(context=tls, timeout=8, encoding="utf-8")
        with _interrupt_on_cancel(ftp, cancellation), ftp:
            ftp.trust_server_pasv_ipv4_address = False
            cancellation.raise_if_cancelled()
            ftp.connect(profile.host, profile.port)
            stage = "control TLS"
            ftp.auth()
            if (profile.certificate_sha256 and
                    sha256(ftp.sock.getpeercert(binary_form=True)).hexdigest() != profile.certificate_sha256):
                raise DeploymentError("The FTPS certificate does not match the configured SHA-256 pin.")
            stage = "login"
            ftp.login(*login)
            stage = "data"
            ftp.prot_p()
            ftp.set_pasv(True)
            stage = "root"
            ftp.cwd(profile.remote_root)
            if ftp.pwd() != profile.remote_root:
                raise DeploymentError("The host reported a different deployment root. Configure its canonical FTP directory.")
            stage = "transfer"
            yield RemoteTree(ftp, profile.remote_root, cancellation)
        cancellation.raise_if_cancelled()
    except DeploymentError:
        cancellation.raise_if_cancelled()
        raise
    except ssl.SSLCertVerificationError:
        cancellation.raise_if_cancelled()
        raise DeploymentError("FTPS certificate validation failed. Check the hosting hostname, certificate chain and expiry.") from None
    except ssl.SSLError:
        cancellation.raise_if_cancelled()
        raise DeploymentError(f"Secure FTPS negotiation failed during {stage}. Check explicit TLS and protected passive data support.") from None
    except UnicodeError:
        cancellation.raise_if_cancelled()
        raise DeploymentError("The host returned invalid text. Confirm the FTPS account supports UTF-8.") from None
    except all_errors as exc:
        cancellation.raise_if_cancelled()
        # Inspect only the FTP status code. Never propagate raw server replies.
        code = _reply_code(exc)
        if isinstance(exc, TimeoutError):
            message = f"FTPS timed out during {stage}."
        elif stage == "login":
            message = "FTPS login failed. Check the account privately and update the stored login."
        elif stage == "root":
            message = "The configured FTPS deployment directory is unavailable to this account."
        elif stage == "data" or code in {"425", "522", "534"}:
            message = "The host refused protected passive FTPS data. Ask it to enable encrypted data and compatible TLS session reuse."
        elif stage in {"connect", "control TLS"}:
            message = f"Could not establish explicit FTPS during {stage}. Check the hosting endpoint and TLS support."
        else:
            message = "An FTPS transfer or server operation failed. Check hosting permissions, passive access and quota."
        raise DeploymentError(message) from None


def _reply_code(error):
    match = re.match(r"^[45][0-9]{2}(?=\s|-|$)", str(error)) if isinstance(error, FTPError) else None
    return match.group() if match else None


class RemoteTree:
    def __init__(self, ftp, root, cancellation):
        self.ftp = ftp
        self.root = root
        self.cancellation = cancellation
        self.listings = {}

    def probe(self):
        self.listings.clear()
        self._list("")

    def _absolute(self, path):
        return self.root.rstrip("/") + "/" + relative_path(path) if path else self.root

    @staticmethod
    def _command(operation, path, action, *args, **kwargs):
        try:
            return action(*args, **kwargs)
        except ssl.SSLCertVerificationError:
            raise
        except all_errors as error:
            code = _reply_code(error)
            if operation == "list directory" and code in {"500", "501", "502", "504"}:
                raise DeploymentError("The FTPS host must support MLSD with file and directory types.") from None
            if code:
                reason = f"server reply {code}"
            elif isinstance(error, TimeoutError):
                reason = "connection timed out"
            elif isinstance(error, ssl.SSLError):
                reason = "encrypted data connection failed"
            else:
                reason = "connection or protocol error"
            raise DeploymentError(f"FTPS could not {operation} {path or '/'} ({reason}).") from None

    def _list(self, directory):
        self.cancellation.raise_if_cancelled()
        if directory in self.listings:
            return self.listings[directory]
        entries = {}
        lines = 0

        def collect(line):
            nonlocal lines
            self.cancellation.raise_if_cancelled()
            lines += 1
            if lines > 4096:
                raise DeploymentError("A remote directory exceeds the safe listing limit.")
            facts, separator, name = line.partition(" ")
            if not separator or not name or "/" in name or "\\" in name:
                raise DeploymentError("The host returned an invalid MLSD directory listing.")
            if name in (".", ".."):
                return
            if len(name) > 180:
                return
            values = [item[5:].lower() for item in facts.split(";") if item.lower().startswith("type=")]
            key = name.casefold()
            if key in entries:
                # Case aliases and duplicates cannot be safely targeted.
                entries[key] = (None, None)
            else:
                entries[key] = (name, values[0] if len(values) == 1 else None)

        self._command("list directory", directory, self.ftp.retrlines,
                      "MLSD " + self._absolute(directory), collect)
        if len(self.listings) >= 16:
            self.listings.clear()
        self.listings[directory] = entries
        return entries

    def _kind(self, directory, name):
        entry = self._list(directory).get(name.casefold())
        if entry is None:
            return None
        actual, kind = entry
        if actual != name or kind not in ("file", "dir"):
            raise DeploymentError("A targeted remote path has an ambiguous name or unsupported file type.")
        return kind

    def _parent(self, path, *, create=None):
        components = relative_path(path).split("/")
        directory = ""
        for name in components[:-1]:
            child = f"{directory}/{name}" if directory else name
            kind = self._kind(directory, name)
            if kind is None:
                if create is None:
                    return None
                if child not in create:
                    raise DeploymentError("A remote directory changed during deployment. Preview it again.")
                self.cancellation.raise_if_cancelled()
                self._command("create directory", child, self.ftp.mkd, self._absolute(child))
                self.listings.pop(directory, None)
                kind = self._kind(directory, name)
            if kind != "dir":
                raise DeploymentError("A targeted remote directory is blocked by a file or unsupported type.")
            directory = child
        return directory, components[-1]

    def missing_directories(self, path):
        components = relative_path(path).split("/")[:-1]
        directory = ""
        for index, name in enumerate(components):
            kind = self._kind(directory, name)
            if kind is None:
                return {"/".join(components[:end]) for end in range(index + 1, len(components) + 1)}
            if kind != "dir":
                raise DeploymentError("A targeted remote directory is blocked by a file or unsupported type.")
            directory = f"{directory}/{name}" if directory else name
        return set()

    def read(self, path, limit):
        parent = self._parent(path)
        kind = self._kind(*parent) if parent is not None else None
        if kind is None:
            return None
        if kind != "file":
            raise DeploymentError("A targeted remote filename is occupied by a directory.")
        content = BytesIO()

        def collect(chunk):
            self.cancellation.raise_if_cancelled()
            if content.tell() + len(chunk) > limit:
                raise DeploymentError("Remote files exceed the bounded deployment size.")
            content.write(chunk)

        self._command("read", path, self.ftp.retrbinary,
                      "RETR " + self._absolute(path), collect, blocksize=64 * 1024)
        return content.getvalue()

    def replace(self, path, content, expected, limit, directories):
        self.listings.clear()
        if content is None:
            if digest(self.read(path, limit)) != expected:
                raise DeploymentError("A remote file changed before deletion. Preview it again.")
            self.cancellation.raise_if_cancelled()
            self._command("delete", path, self.ftp.delete, self._absolute(path))
        else:
            directory, _ = self._parent(path, create=directories)
            name = "_orsi_upload_" + uuid4().hex
            temporary = f"{directory}/{name}" if directory else name
            if self._kind(directory, name) is not None:
                raise DeploymentError("Could not reserve a temporary FTPS filename.")
            self.cancellation.raise_if_cancelled()
            self._command("stage upload for", path, self.ftp.storbinary,
                          "STOR " + self._absolute(temporary), BytesIO(content),
                          blocksize=64 * 1024, callback=lambda _: self.cancellation.raise_if_cancelled())
            self.listings.clear()
            if digest(self.read(temporary, limit)) != digest(content):
                raise DeploymentError("FTPS temporary upload failed checksum verification.")
            if digest(self.read(path, limit)) != expected:
                raise DeploymentError("The remote file changed before replacement. Preview it again.")
            self.cancellation.raise_if_cancelled()
            # Never delete the live file as a fallback for a host that rejects replacement rename.
            self._command("rename staged upload to", path, self.ftp.rename,
                          self._absolute(temporary), self._absolute(path))
        self.listings.clear()
        if digest(self.read(path, limit)) != digest(content):
            raise DeploymentError("The remote file failed checksum verification after the change.")


def digest(content):
    return None if content is None else sha256(content).hexdigest()


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def verify_https(url, cancellation, *, login=None, expected=None):
    if not url:
        return {"https": "not_configured", "served_build": "not_checked"}
    cancellation.raise_if_cancelled()
    tls = tls_context()
    opener = build_opener(ProxyHandler({}), HTTPSHandler(context=tls), _NoRedirect())
    def check(headers=None):
        request_headers = {"Accept-Encoding": "identity", **(headers or {})}
        with opener.open(Request(url, headers=request_headers, method="GET"), timeout=8) as response:
            if not 200 <= response.status < 300:
                raise DeploymentError("The configured HTTPS page did not return a success status.")
            if expected is None:
                return "no_matching_local_path"
            size, checksum = expected
            received = sha256()
            remaining = size + 1
            deadline = monotonic() + 8
            while remaining:
                cancellation.raise_if_cancelled()
                if monotonic() >= deadline:
                    raise TimeoutError()
                chunk = response.read1(min(remaining, 64 * 1024))
                if not chunk:
                    break
                remaining -= len(chunk)
                received.update(chunk)
            return "page_matches" if remaining == 1 and received.hexdigest() == checksum else "page_differs"

    try:
        served_build = check()
    except HTTPError as error:
        with error:
            challenged = error.code == 401 and any(
                re.match(r"^\s*Basic(?:\s|$)", header, re.IGNORECASE)
                for header in error.headers.get_all("WWW-Authenticate", []))
        if not challenged:
            raise DeploymentError(f"The configured HTTPS page returned HTTP {error.code}. Use its final HTTPS address.") from None
        cancellation.raise_if_cancelled()
        try:
            credentials = login() if login is not None else None
        except Exception:
            raise DeploymentError("The saved website login could not be opened. Check the encrypted profile.") from None
        if credentials is None:
            raise DeploymentError("The website requires a login. Save its website username and password in website publishing settings.") from None
        authorization = b64encode(":".join(credentials).encode("utf-8")).decode("ascii")
        try:
            served_build = check({"Authorization": "Basic " + authorization})
        except (URLError, OSError, ValueError, HTTPException):
            raise DeploymentError("The password-protected website could not be verified. Check its saved website login and HTTPS address.") from None
        cancellation.raise_if_cancelled()
        return {"https": "verified_authenticated", "served_build": served_build}
    except (URLError, OSError, ValueError, HTTPException):
        raise DeploymentError("The configured HTTPS page could not be verified. Check its certificate, URL and response status.") from None
    cancellation.raise_if_cancelled()
    return {"https": "verified", "served_build": served_build}
