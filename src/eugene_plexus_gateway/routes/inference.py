"""The front doors: /v1/models, /v1/chat/completions, /v1/embeddings, /v1/messages,
/v1/responses, Gemini, media, moderation, rerank and SystemOne.

The implementations live in per-door modules under `routes/doors/`; this
module re-exports the combined `router` and every symbol historically
imported from `eugene_plexus_gateway.routes.inference`.
"""

from __future__ import annotations

from .doors import router as router
from .doors._prepare import _SAYS_NOTHING_WAS_SENT as _SAYS_NOTHING_WAS_SENT
from .doors._prepare import _UNCONFIRMED_INPUT as _UNCONFIRMED_INPUT
from .doors._prepare import _cannot_count as _cannot_count
from .doors._prepare import _cannot_count_in_openai_words as _cannot_count_in_openai_words
from .doors._prepare import _Count as _Count
from .doors._prepare import _count_of as _count_of
from .doors._prepare import _count_with_a_backend as _count_with_a_backend
from .doors._prepare import _counted as _counted
from .doors._prepare import _drops_reasoning_effort as _drops_reasoning_effort
from .doors._prepare import _not_honoured_by as _not_honoured_by
from .doors._prepare import _output_cap as _output_cap
from .doors._prepare import _prepare as _prepare
from .doors._prepare import _Serving as _Serving
from .doors._prepare import _to_driver_message as _to_driver_message
from .doors._prepare import _to_driver_response_format as _to_driver_response_format
from .doors._prepare import _to_driver_tool_choice as _to_driver_tool_choice
from .doors._prepare import _to_driver_tools as _to_driver_tools
from .doors._prepare import _to_generate_request as _to_generate_request
from .doors._prepare import _unconfirmed_input as _unconfirmed_input
from .doors._shared import _DOORS as _DOORS
from .doors._shared import _TRUNCATION_CHARS_PER_TOKEN as _TRUNCATION_CHARS_PER_TOKEN
from .doors._shared import (
    _TRUNCATION_ESTIMATE_CHARS_PER_TOKEN as _TRUNCATION_ESTIMATE_CHARS_PER_TOKEN,
)
from .doors._shared import _TRUNCATION_MIN_CHARS as _TRUNCATION_MIN_CHARS
from .doors._shared import _TRUNCATION_NEAR_FULL as _TRUNCATION_NEAR_FULL
from .doors._shared import _affinity_kind as _affinity_kind
from .doors._shared import _any_backend_carries_tools as _any_backend_carries_tools
from .doors._shared import _auth as _auth
from .doors._shared import _await_starting as _await_starting
from .doors._shared import _control_root_hint as _control_root_hint
from .doors._shared import _cut_to_window as _cut_to_window
from .doors._shared import _door_path as _door_path
from .doors._shared import _driver_failure as _driver_failure
from .doors._shared import _driver_failure_status as _driver_failure_status
from .doors._shared import _error as _error
from .doors._shared import _Failure as _Failure
from .doors._shared import _lifecycle as _lifecycle
from .doors._shared import _metrics as _metrics
from .doors._shared import _no_door_yet as _no_door_yet
from .doors._shared import _no_such_model as _no_such_model
from .doors._shared import _not_ready as _not_ready
from .doors._shared import _note_usage as _note_usage
from .doors._shared import _outside_group as _outside_group
from .doors._shared import _prompt_chars as _prompt_chars
from .doors._shared import _prompt_truncated as _prompt_truncated
from .doors._shared import _record as _record
from .doors._shared import _Recording as _Recording
from .doors._shared import _routing as _routing
from .doors._shared import _routing_info as _routing_info
from .doors._shared import _search_suggestions as _search_suggestions
from .doors._shared import _searches_run as _searches_run
from .doors._shared import _serve_failure as _serve_failure
from .doors._shared import _served_window as _served_window
from .doors._shared import _still_starting as _still_starting
from .doors._shared import _store as _store
from .doors._shared import _swap_wait_seconds as _swap_wait_seconds
from .doors._shared import _timeout_seconds as _timeout_seconds
from .doors._shared import _tool_rows as _tool_rows
from .doors._shared import _tools_unsupported as _tools_unsupported
from .doors._shared import _trace_parent as _trace_parent
from .doors._shared import _warn_if_truncated as _warn_if_truncated
from .doors._shared import _wrong_first_target as _wrong_first_target
from .doors._shared import _wrong_surface as _wrong_surface
from .doors._shared import log as log
from .doors.anthropic import _less_carried_cache as _less_carried_cache
from .doors.anthropic import _stream_anthropic as _stream_anthropic
from .doors.anthropic import count_anthropic_message_tokens as count_anthropic_message_tokens
from .doors.anthropic import create_anthropic_message as create_anthropic_message
from .doors.embeddings_rerank import _EMBEDDING_IGNORED as _EMBEDDING_IGNORED
from .doors.embeddings_rerank import _encode_embedding as _encode_embedding
from .doors.embeddings_rerank import _ignored_embedding_settings as _ignored_embedding_settings
from .doors.embeddings_rerank import _ignored_header as _ignored_header
from .doors.embeddings_rerank import _models_serving as _models_serving
from .doors.embeddings_rerank import _moderation_model as _moderation_model
from .doors.embeddings_rerank import _rerank_model as _rerank_model
from .doors.embeddings_rerank import create_decision as create_decision
from .doors.embeddings_rerank import create_embedding as create_embedding
from .doors.embeddings_rerank import create_moderation as create_moderation
from .doors.embeddings_rerank import create_rerank as create_rerank
from .doors.gemini import _gemini_failure as _gemini_failure
from .doors.gemini import _stream_gemini as _stream_gemini
from .doors.gemini import create_gemini_content as create_gemini_content
from .doors.gemini import list_models as list_models
from .doors.gemini import retrieve_model as retrieve_model
from .doors.media import _audio_to_text as _audio_to_text
from .doors.media import _handles as _handles
from .doors.media import _image_refused as _image_refused
from .doors.media import _no_such_video as _no_such_video
from .doors.media import _owner as _owner
from .doors.media import _record_images as _record_images
from .doors.media import _serve_images as _serve_images
from .doors.media import _stream_images as _stream_images
from .doors.media import _transcription_body as _transcription_body
from .doors.media import _transcription_usage as _transcription_usage
from .doors.media import _video_backend as _video_backend
from .doors.media import create_image as create_image
from .doors.media import create_image_edit as create_image_edit
from .doors.media import create_image_variation as create_image_variation
from .doors.media import create_speech as create_speech
from .doors.media import create_transcription as create_transcription
from .doors.media import create_translation as create_translation
from .doors.media import create_video as create_video
from .doors.media import download_video as download_video
from .doors.media import list_videos as list_videos
from .doors.media import retrieve_video as retrieve_video
from .doors.openai_chat import _FINISH_BY_DRIVER_REASON as _FINISH_BY_DRIVER_REASON
from .doors.openai_chat import _completion_body as _completion_body
from .doors.openai_chat import _completion_finish as _completion_finish
from .doors.openai_chat import _completion_routing as _completion_routing
from .doors.openai_chat import _completion_usage as _completion_usage
from .doors.openai_chat import _finish_reason as _finish_reason
from .doors.openai_chat import _legacy_finish as _legacy_finish
from .doors.openai_chat import _openai_usage as _openai_usage
from .doors.openai_chat import _progress_of as _progress_of
from .doors.openai_chat import _stream_completion as _stream_completion
from .doors.openai_chat import _stream_text_completion as _stream_text_completion
from .doors.openai_chat import _text_completion as _text_completion
from .doors.openai_chat import _to_chat_completion as _to_chat_completion
from .doors.openai_chat import _to_legacy_function_call as _to_legacy_function_call
from .doors.openai_chat import _to_openai_annotations as _to_openai_annotations
from .doors.openai_chat import _to_openai_audio as _to_openai_audio
from .doors.openai_chat import _to_openai_audio_delta as _to_openai_audio_delta
from .doors.openai_chat import _to_openai_logprobs as _to_openai_logprobs
from .doors.openai_chat import _to_openai_tool_call_deltas as _to_openai_tool_call_deltas
from .doors.openai_chat import _to_openai_tool_calls as _to_openai_tool_calls
from .doors.openai_chat import create_chat_completion as create_chat_completion
from .doors.openai_chat import create_completion as create_completion
from .doors.responses import _compaction_sealer as _compaction_sealer
from .doors.responses import _end_responses as _end_responses
from .doors.responses import _respond_stream as _respond_stream
from .doors.responses import _stream_responses as _stream_responses
from .doors.responses import compact_response as compact_response
from .doors.responses import count_response_input_tokens as count_response_input_tokens
from .doors.responses import create_response as create_response

__all__ = [
    "_DOORS",
    "_EMBEDDING_IGNORED",
    "_FINISH_BY_DRIVER_REASON",
    "_SAYS_NOTHING_WAS_SENT",
    "_TRUNCATION_CHARS_PER_TOKEN",
    "_TRUNCATION_ESTIMATE_CHARS_PER_TOKEN",
    "_TRUNCATION_MIN_CHARS",
    "_TRUNCATION_NEAR_FULL",
    "_UNCONFIRMED_INPUT",
    "_Count",
    "_Failure",
    "_Recording",
    "_Serving",
    "_affinity_kind",
    "_any_backend_carries_tools",
    "_audio_to_text",
    "_auth",
    "_await_starting",
    "_cannot_count",
    "_cannot_count_in_openai_words",
    "_compaction_sealer",
    "_completion_body",
    "_completion_finish",
    "_completion_routing",
    "_completion_usage",
    "_control_root_hint",
    "_count_of",
    "_count_with_a_backend",
    "_counted",
    "_cut_to_window",
    "_door_path",
    "_driver_failure",
    "_driver_failure_status",
    "_drops_reasoning_effort",
    "_encode_embedding",
    "_end_responses",
    "_error",
    "_finish_reason",
    "_gemini_failure",
    "_handles",
    "_ignored_embedding_settings",
    "_ignored_header",
    "_image_refused",
    "_legacy_finish",
    "_less_carried_cache",
    "_lifecycle",
    "_metrics",
    "_models_serving",
    "_moderation_model",
    "_no_door_yet",
    "_no_such_model",
    "_no_such_video",
    "_not_honoured_by",
    "_not_ready",
    "_note_usage",
    "_openai_usage",
    "_output_cap",
    "_outside_group",
    "_owner",
    "_prepare",
    "_progress_of",
    "_prompt_chars",
    "_prompt_truncated",
    "_record",
    "_record_images",
    "_rerank_model",
    "_respond_stream",
    "_routing",
    "_routing_info",
    "_search_suggestions",
    "_searches_run",
    "_serve_failure",
    "_serve_images",
    "_served_window",
    "_still_starting",
    "_store",
    "_stream_anthropic",
    "_stream_completion",
    "_stream_gemini",
    "_stream_images",
    "_stream_responses",
    "_stream_text_completion",
    "_swap_wait_seconds",
    "_text_completion",
    "_timeout_seconds",
    "_to_chat_completion",
    "_to_driver_message",
    "_to_driver_response_format",
    "_to_driver_tool_choice",
    "_to_driver_tools",
    "_to_generate_request",
    "_to_legacy_function_call",
    "_to_openai_annotations",
    "_to_openai_audio",
    "_to_openai_audio_delta",
    "_to_openai_logprobs",
    "_to_openai_tool_call_deltas",
    "_to_openai_tool_calls",
    "_tool_rows",
    "_tools_unsupported",
    "_trace_parent",
    "_transcription_body",
    "_transcription_usage",
    "_unconfirmed_input",
    "_video_backend",
    "_warn_if_truncated",
    "_wrong_first_target",
    "_wrong_surface",
    "compact_response",
    "count_anthropic_message_tokens",
    "count_response_input_tokens",
    "create_anthropic_message",
    "create_chat_completion",
    "create_completion",
    "create_decision",
    "create_embedding",
    "create_gemini_content",
    "create_image",
    "create_image_edit",
    "create_image_variation",
    "create_moderation",
    "create_rerank",
    "create_response",
    "create_speech",
    "create_transcription",
    "create_translation",
    "create_video",
    "download_video",
    "list_models",
    "list_videos",
    "log",
    "retrieve_model",
    "retrieve_video",
    "router",
]
