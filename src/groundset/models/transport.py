import urllib.request
from http.client import HTTPResponse
from typing import cast

from groundset.config import is_loopback


def open_url(request: urllib.request.Request, timeout: float) -> HTTPResponse:
    """`urlopen`, except that a request to this computer ignores any configured proxy.

    The gate lets text through to a loopback host, so a proxy must not carry it elsewhere.
    """
    if is_loopback(request.full_url):
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return cast(HTTPResponse, direct.open(request, timeout=timeout))
    return cast(HTTPResponse, urllib.request.urlopen(request, timeout=timeout))
