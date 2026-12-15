"""Exercise podcast preparation in Streamlit without external services."""

import time
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import ai_podcast as podcast


class PodcastWorkflowTests(unittest.TestCase):
    def connected_app(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(podcast, "SCRAPED_DIR", directory))
        self.enterContext(patch.object(podcast, "IS_STREAMLIT_CLOUD", False))
        self.enterContext(patch.object(podcast, "GOOGLE_API_KEY", ""))
        self.enterContext(patch.object(podcast, "_handle_linkedin_oauth"))

        app = AppTest.from_string("import ai_podcast\nai_podcast.main()")
        app.session_state.linkedin_token = "test-token"
        app.session_state.token_expires = time.time() + 3600
        app.session_state.author_id = "test-author"
        return app.run()

    def test_episode_details_keep_missing_audio_action_visible(self):
        app = self.connected_app()
        episode = {"title": "Test episode", "url": "https://example.com/episode", "audio_url": ""}
        with patch.object(podcast, "scrape_latest_episode", return_value=episode):
            next(button for button in app.button if button.label == "Fetch Latest Episode").click().run()
        self.assertFalse(app.exception)
        details = next(panel for panel in app.expander if panel.label == "Episode details")
        self.assertTrue(any(episode["url"] in item.value for item in details.markdown))
        self.assertFalse(details.text_input)
        self.assertFalse(app.text_input(key="manual_audio_url").disabled)
        self.assertEqual(sum(episode["title"] in item.value for item in app.markdown), 1)

    def test_prepare_follows_source_and_populates_editors_without_publishing(self):
        episode = {"title": "Test episode", "url": "https://example.com", "audio_url": "https://example.com/test.mp3"}
        self.enterContext(patch.object(podcast, "scrape_latest_episode", return_value=episode))
        self.enterContext(patch.object(podcast, "download_audio", return_value="test.mp3"))
        self.enterContext(patch.object(podcast, "upload_and_transcribe", return_value="Transcript"))
        self.enterContext(patch.object(podcast, "generate_linkedin_article", return_value="Draft"))
        publish = self.enterContext(patch.object(podcast, "post_to_linkedin"))

        app = self.connected_app()
        self.assertFalse(app.exception)
        labels = [button.label for button in app.button]
        self.assertEqual(labels.count("Prepare All"), 1)
        start = labels.index("Set URL")
        self.assertEqual(labels[start:start + 3], ["Set URL", "Prepare All", "Download & Transcribe"])
        self.assertGreater(labels.index("Do All"), labels.index("Publish to LinkedIn"))

        app.checkbox(key="doall_save_audio").uncheck()
        app.button[labels.index("Prepare All")].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.text_area(key="transcript_editor").value, "Transcript")
        self.assertEqual(app.text_area(key="article_editor").value, "Draft")
        publish.assert_not_called()
