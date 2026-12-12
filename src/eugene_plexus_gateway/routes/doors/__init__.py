"""API door routers for the gateway front door, composed in registration order."""

from __future__ import annotations

from fastapi import APIRouter

from . import anthropic, embeddings_rerank, gemini, mcp, media, openai_chat, responses

router = APIRouter(tags=["inference"])
router.include_router(gemini.router)
router.include_router(openai_chat.router)
router.include_router(anthropic.router)
router.include_router(responses.router)
router.include_router(embeddings_rerank.router)
router.include_router(media.router)
# Row 79: Eugene's own MCP server, a front door like the others.
router.include_router(mcp.router)

__all__ = [
    "anthropic",
    "embeddings_rerank",
    "gemini",
    "mcp",
    "media",
    "openai_chat",
    "responses",
    "router",
]
