"""Public HTTP only, with DNS pinned through connection and every redirect."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import http.client
import ipaddress
import socket
import zlib
from time import monotonic
from urllib.parse import parse_qsl, quote, unquote, urlencode, urljoin, urlsplit, urlunsplit

from app.security.credential_data import contains_credential
from app.security.network_transport import tls_context

MAX_DOWNLOAD = 2 * 1024 * 1024
_PRIVATE_QUERY_FIELDS = {"access_token", "api_key", "apikey", "key", "password", "signature",
                         "sig", "token", "x-amz-credential", "x-amz-signature"}


class WebError(Exception):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class WebRedirect(WebError):
    def __init__(self, url):
        super().__init__("redirect_requires_approval")
        self.url = url


class WebRateLimit(WebError):
    def __init__(self, retry_after):
        super().__init__("rate_limited")
        self.retry_after = retry_after


def _retry_after_seconds(header):
    if not header or len(header) > 128:
        return None
    header = header.strip()
    if header.isascii() and header.isdecimal() and len(header) <= 10:
        return int(header)
    try:
        deadline = parsedate_to_datetime(header)
        if deadline.tzinfo is not None:
            return max(0, (deadline - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def public_url(url):
    try:
        if (not isinstance(url, str) or len(url) > 2048
                or any(ord(c) < 33 or ord(c) == 127 for c in url) or "\\" in url):
            raise ValueError
        parts = urlsplit(url)
        host = parts.hostname
        if (parts.scheme not in {"http", "https"} or not host or parts.username is not None
                or parts.password is not None or "%" in host):
            raise ValueError
        port = parts.port if parts.port is not None else (443 if parts.scheme == "https" else 80)
        if port != (443 if parts.scheme == "https" else 80):
            raise ValueError
        host = host.rstrip(".").encode("idna").decode("ascii").lower()
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
            raise ValueError
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if "." not in host or any(not label or len(label) > 63 or
                    any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in label)
                    or label.startswith("-") or label.endswith("-") for label in host.split(".")):
                raise ValueError
        else:
            if not public_ip(address):
                raise ValueError
        authority = f"[{host}]" if ":" in host else host
        normalized = urlunsplit((parts.scheme, authority,
            quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~"),
            quote(parts.query, safe="%&=+/?@!$'()*,:;~-._"), ""))
        if len(normalized) > 2048:
            raise ValueError
        return normalized
    except (ValueError, UnicodeError):
        raise WebError("blocked_url") from None


def public_ip(address):
    return (address.is_global and not address.is_multicast and not address.is_reserved
            and not (isinstance(address, ipaddress.IPv6Address) and
                     (address.ipv4_mapped is not None or address.sixtofour is not None
                      or address.teredo is not None)))


def public_read_url(url):
    """Require the same unauthenticated HTTPS URL for entry and redirects."""
    normalized = public_url(url)
    parts = urlsplit(normalized)
    try:
        parameters = parse_qsl(parts.query, max_num_fields=256)
    except ValueError:
        raise WebError("blocked_url") from None
    if (parts.scheme != "https"
            or any(name.casefold() in _PRIVATE_QUERY_FIELDS and value for name, value in parameters)
            or contains_credential([unquote(parts.path).split("/"), [{name: value} for name, value in parameters]])):
        raise WebError("blocked_url")
    return normalized


def public_addresses(host, port):
    try:
        addresses = list(dict.fromkeys(item[4][0] for item in
            socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)))
    except OSError:
        raise WebError("network_unavailable") from None
    if not addresses or any(not public_ip(ipaddress.ip_address(value)) for value in addresses):
        raise WebError("blocked_url")
    return addresses


def fetch(url, *, timeout=20, search_params=None, allow_redirects=True):
    deadline = monotonic() + timeout
    url = public_read_url(url)
    for hop in range(4):
        parts = urlsplit(url)
        if search_params is not None and parts.hostname != "html.duckduckgo.com":
            raise WebError("blocked_url")
        port = 443
        addresses = public_addresses(parts.hostname, port)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise WebError("timeout")
        connection = http.client.HTTPSConnection(parts.hostname, port, timeout=remaining,
            context=tls_context())
        # Keep the original hostname for Host/SNI/certificate verification, but never
        # resolve it a second time when opening the socket (DNS rebinding).
        connection._create_connection = lambda target, timeout, source_address=None: socket.create_connection(
            (addresses[0], port), timeout=timeout, source_address=source_address)
        try:
            headers = {"User-Agent": "ORSI/0.1 (public web reader)",
                "Accept": "text/html,application/xhtml+xml,text/plain", "Accept-Encoding": "gzip, deflate"}
            # Search arguments are separately bounded. Encode them after URL
            # validation so multibyte terms do not count against the link limit.
            query = urlencode(search_params) if hop == 0 and search_params is not None else parts.query
            target = urlunsplit(("", "", parts.path or "/", query, ""))
            connection.request("GET", target, None, headers)
            response = connection.getresponse()
            if response.status in {301, 302, 303, 307, 308}:
                location = response.getheader("Location")
                if not location or hop == 3:
                    raise WebError("redirect_limit")
                # urljoin strips some malformed characters before URL validation.
                if any(ord(c) < 33 or ord(c) == 127 for c in location) or "\\" in location:
                    raise WebError("blocked_url")
                try:
                    destination = public_read_url(urljoin(url, location))
                except ValueError:
                    raise WebError("blocked_url") from None
                if search_params is not None and urlsplit(destination).hostname != parts.hostname:
                    raise WebError("blocked_url")
                if not allow_redirects:
                    raise WebRedirect(destination)
                url = destination
                continue
            if response.status == 429:
                raise WebRateLimit(_retry_after_seconds(response.getheader("Retry-After")))
            if response.status in {202, 401, 403}:
                raise WebError("blocked")
            if response.status != 200:
                raise WebError("http_error")
            content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
                raise WebError("unsupported_content")
            encoding = response.getheader("Content-Encoding", "identity").lower()
            if encoding not in {"identity", "", "gzip", "deflate"}:
                raise WebError("unsupported_encoding")
            decoder = (zlib.decompressobj(16 + zlib.MAX_WBITS if encoding == "gzip" else zlib.MAX_WBITS)
                if encoding in {"gzip", "deflate"} else None)
            length = response.getheader("Content-Length")
            if length is not None and (not length.isdecimal() or int(length) > MAX_DOWNLOAD):
                raise WebError("download_limit")
            data = bytearray()
            downloaded = 0
            while True:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise WebError("timeout")
                if connection.sock is not None:
                    connection.sock.settimeout(remaining)
                chunk = response.read1(min(65536, MAX_DOWNLOAD + 1 - downloaded))
                if not chunk:
                    if decoder is not None and (not decoder.eof or decoder.unused_data):
                        raise WebError("unsupported_encoding")
                    return url, bytes(data), content_type
                downloaded += len(chunk)
                data.extend(decoder.decompress(chunk, MAX_DOWNLOAD + 1 - len(data)) if decoder else chunk)
                if len(data) > MAX_DOWNLOAD or downloaded > MAX_DOWNLOAD:
                    raise WebError("download_limit")
        except zlib.error:
            raise WebError("unsupported_encoding") from None
        except (TimeoutError, socket.timeout):
            raise WebError("timeout") from None
        except (OSError, http.client.HTTPException):
            raise WebError("network_unavailable") from None
        finally:
            connection.close()
    raise WebError("redirect_limit")
