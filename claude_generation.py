"""Shared Claude Messages API settings for article and event generation."""

from typing import Optional

from anthropic import Anthropic
from anthropic.types import Message


SONNET_5_5 = "claude-sonnet-5-5"


def resolve_sonnet_model(configured: Optional[str]) -> str:
    model = (configured or "").strip()
    # Existing deployments may still pin either retired Sonnet 4.5 ID.
    if model in {"", "claude-sonnet-4-5", "claude-sonnet-4-5-20250929"}:
        return SONNET_5_5
    return model


def create_text_message(
    client: Anthropic, *, model: str, prompt: str, max_tokens: int, temperature: float
) -> Message:
    options: dict[str, object]
    if model == SONNET_5_5:
        # Sonnet 5.5 rejects temperature. Keep the token budget for visible text,
        # including the 100-token theme extraction request.
        options = {
            "thinking": {"type": "between_tools"},
            "output_config": {"effort": "medium"},
        }
    else:
        options = {"temperature": temperature}

    return client.messages.create(
        model=model,
        max_tokens=max_tokens,
        extra_body=options,
        messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
    )
