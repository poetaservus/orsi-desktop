"""Transport defaults for private inference requests."""
import ssl
from functools import lru_cache
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, build_opener
from urllib.parse import urlsplit


def tls_context():
    import certifi
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_verify_locations(cafile=certifi.where())
    return context


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


@lru_cache(maxsize=1)
def _direct_opener():
    return build_opener(ProxyHandler({}), NoRedirect(), HTTPSHandler(context=tls_context()))


def direct_urlopen(request, *, timeout):
    from app.security.confidentiality import restricted_local
    if restricted_local():
        raise PermissionError("External inference is disabled for this Restricted Local launch.")
    return _direct_opener().open(request, timeout=timeout)


def local_inference_urlopen(request, *, timeout):
    """Use only the numeric loopback origin of the owned llama-server."""
    endpoint = urlsplit(request.full_url)
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1"
            or endpoint.username is not None or endpoint.port is None or endpoint.port == 0):
        raise PermissionError("Local inference must use its owned loopback connection.")
    return _direct_opener().open(request, timeout=timeout)
