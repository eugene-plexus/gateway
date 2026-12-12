"""`/mcp`: Eugene's own MCP server (row 79), a front door like the others.

The route declares `require_authorized`, so the credential is checked from the headers
before a byte of the body is read (`FrontDoorFirst`, by the same walk that finds every
door), the body is bounded at `mcp_door.BODY_BYTES` (`DoorBodyLimit`), and client
admission wraps the request. The tools are in `mcp_door`.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from starlette.types import Receive, Scope, Send

from ... import mcp_door
from ._shared import _auth, _error

router = APIRouter(tags=["mcp"])

#: The key belongs in a header: an address is kept in logs, histories and proxies.
IN_THE_ADDRESS = (
    "Send the key in the Authorization header, not in the address: an address is kept in "
    "logs and histories."
)


class _Served(Response):
    """Hands the request, unread, to the MCP session manager."""

    def __init__(self, door: mcp_door.McpDoor) -> None:
        super().__init__()
        self.door = door

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self.door.serve(scope, receive, send)


@router.api_route(mcp_door.PATH, methods=["POST", "GET", "DELETE"], dependencies=_auth)
async def mcp(request: Request) -> Response:
    if request.method != "POST":
        # Stateless: no stream of server messages to open, and no session to end.
        return JSONResponse(
            {
                "error": {
                    "message": "This MCP server is stateless: only POST is served here.",
                    "type": "invalid_request_error",
                }
            },
            status_code=405,
            headers={"Allow": "POST"},
        )
    if request.scope.get("query_string"):
        return _error(code=400, message=IN_THE_ADDRESS, error_type="invalid_request_error")
    door = getattr(request.app.state, "mcp", None)
    if not isinstance(door, mcp_door.McpDoor) or door.manager is None:
        return _error(
            code=503,
            message="The gateway is starting or stopping. Try again in a moment.",
            error_type="service_unavailable",
        )
    return _Served(door)
