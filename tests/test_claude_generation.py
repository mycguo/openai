"""Check the serialized Claude requests without contacting Anthropic."""

import json
import unittest
from unittest.mock import patch

import httpx
import langsmith as ls
from anthropic import Anthropic

from claude_generation import resolve_sonnet_model

with patch("streamlit.runtime.secrets.Secrets.get", return_value=None):
    import ai_podcast
    import events


class ClaudeGenerationTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.enterContext(ls.tracing_context(enabled=False))
        client = self.enterContext(
            Anthropic(
                api_key="test",
                http_client=httpx.Client(transport=httpx.MockTransport(self.respond)),
            )
        )
        for app in (ai_podcast, events):
            self.enterContext(patch.object(app, "_create_anthropic_client", return_value=client))
            self.enterContext(patch.object(app, "ANTHROPIC_SONNET_MODEL", resolve_sonnet_model(None)))

    def respond(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        return httpx.Response(200, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "text", "text": "Test output"}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 2},
        })

    def test_default_and_retired_overrides_use_sonnet_5_5(self):
        for model in (None, "", "  ", "claude-sonnet-4-5", "claude-sonnet-4-5-20250929"):
            with self.subTest(model=model):
                self.assertEqual(resolve_sonnet_model(model), "claude-sonnet-5-5")

    def test_article_themes_and_events_send_compatible_requests(self):
        self.assertEqual(ai_podcast.generate_linkedin_article("Transcript"), "Test output")
        self.assertEqual(ai_podcast._extract_key_themes("Article"), "Test output")
        self.assertEqual(events.generate_with_claude("Agenda"), "Test output")
        self.assertEqual([body["max_tokens"] for body in self.requests], [4000, 100, 3000])
        for body in self.requests:
            self.assertEqual(body["model"], "claude-sonnet-5-5")
            self.assertNotIn("temperature", body)
            self.assertEqual(body["thinking"], {"type": "between_tools"})
            self.assertEqual(body["output_config"], {"effort": "medium"})

    def test_supported_override_preserves_sampling_settings(self):
        model = resolve_sonnet_model("claude-sonnet-4-6")
        with patch.object(ai_podcast, "ANTHROPIC_SONNET_MODEL", model):
            ai_podcast.generate_linkedin_article("Transcript")
        body = self.requests[0]
        self.assertEqual(body["model"], "claude-sonnet-4-6")
        self.assertEqual(body["temperature"], 0.7)
        self.assertNotIn("thinking", body)
        self.assertNotIn("output_config", body)
