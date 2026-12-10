import urllib.error
import urllib.request
from email.message import Message
from http.client import HTTPResponse
from typing import IO, cast

from groundset.config import is_loopback
from groundset.models.client import BackendError
from groundset.models.printable import printable


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """urllib would resend the API key to wherever a reply points."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> None:
        return None


def open_url(request: urllib.request.Request, timeout: float) -> HTTPResponse:
    """`urlopen` that sends the request to the configured host and nowhere else.

    A redirect is refused, and a request to this computer ignores any configured proxy: the gate
    lets text through to a loopback host, so a proxy must not carry it elsewhere.
    """
    handlers: list[urllib.request.BaseHandler] = [_NoRedirects()]
    if is_loopback(request.full_url):
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    try:
        return cast(HTTPResponse, opener.open(request, timeout=timeout))
    except urllib.error.HTTPError as err:
        if not 300 <= err.code < 400:
            raise
        target = printable(err.headers.get("Location", "an unnamed address"))
        raise BackendError(
            f"{request.full_url} answered with a redirect to {target}, which is not followed. "
            "If that address is right, set it as host in your config."
        ) from err
