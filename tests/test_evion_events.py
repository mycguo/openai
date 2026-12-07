"""Offline coverage for Evion's public feed and location-based workspaces."""

import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

with patch("streamlit.runtime.secrets.Secrets.get", return_value=None):
    import events
    import events_preparation


class FixedDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        value = cls(2030, 1, 2, 12, tzinfo=timezone.utc)
        return value.astimezone(tz) if tz else value.replace(tzinfo=None)


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def public_event(slug, location=None, **overrides):
    return {
        "id": slug, "slug": slug, "title": f"AI meetup {slug}",
        "event_date": "2030-01-04", "event_time": "18:00:00",
        "category": "ai", "location": location, **overrides,
    }


def discovered_event(slug, location=None, **overrides):
    return {
        "id": slug, "title": f"AI meetup {slug}", "url": f"https://lu.ma/{slug}",
        "start_at": "2030-01-05T02:00:00Z", "location": location,
        "category": "ai", "region": "sf", **overrides,
    }


class EvionRoutingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(events, "datetime", FixedDateTime))

    def feed(self, public=(), discovered=(), hidden=()):
        self.enterContext(patch.object(events, "_fetch_evion_public_events", return_value=list(public)))
        self.enterContext(patch.object(events, "_fetch_evion_discovered_events", return_value=list(discovered)))
        self.enterContext(patch.object(events, "_fetch_evion_hidden_external_urls", return_value=list(hidden)))

    def test_public_and_discovered_events_route_by_location_not_feed_tag(self):
        self.feed(
            public=[public_event("bay", "Bay Area"), public_event("island", "Staten Island, NY")],
            discovered=[
                discovered_event("sf", "Digital Jungle SF"),
                discovered_event("ny", "Brooklyn, NY", region="sf"),
                discovered_event("outside", "Amsterdam, Netherlands", region="sf"),
                discovered_event("unknown", "To Be Announced", region="sf"),
                discovered_event("remote", "Online", region="sf"),
            ],
        )
        ok, _, results = events.generate_evion_region_events()
        self.assertTrue(ok)
        bay = results["Bay Area"]["formatted"]
        ny = results["New York"]["formatted"]
        for slug in ("bay", "sf"):
            self.assertIn(f"AI meetup {slug}", bay)
            self.assertNotIn(f"AI meetup {slug}", ny)
        for slug in ("island", "ny"):
            self.assertIn(f"AI meetup {slug}", ny)
            self.assertNotIn(f"AI meetup {slug}", bay)
        for slug in ("outside", "unknown", "remote"):
            self.assertNotIn(f"AI meetup {slug}", bay + ny)
        for region in results:
            self.assertEqual(results[region]["caption"], "https://evion.app/events")

    def test_public_address_supplies_city_and_timezone(self):
        for city, address, region, time_text in (
            ("San Fransisco", "950 Battery St, San Francisco, CA 94111", "Bay Area", "PST"),
            (None, "20 Washington Street, Brooklyn, NY", "New York", "EST"),
        ):
            with self.subTest(region=region):
                mapped = events._map_evion_public_event(public_event("address", city, address=address))
                self.assertIn(address, mapped["location"])
                self.assertEqual(events._classify_event_region(mapped["location"]), region)
                self.assertIn(time_text, mapped["time_text"])

    def test_discovered_payload_retains_location_and_venue(self):
        mapped = events._map_evion_discovered_event({
            "id": "payload", "region": "sf", "payload": {
                "title": "AI payload meetup", "url": "https://lu.ma/payload",
                "start": "2030-01-05T02:00:00Z", "venueName": "Demo Space",
                "location": "NYC", "address": "123 Broadway, Manhattan",
            },
        })
        self.assertEqual(events._classify_event_region(mapped["location"]), "New York")
        self.assertIn("Demo Space", mapped["location"])
        self.assertIn("123 Broadway", mapped["location"])
        self.assertIn("EST", mapped["time_text"])

    def test_online_flag_excludes_an_event_with_a_physical_city(self):
        self.feed(public=[public_event("online", "San Francisco", is_online=True)])
        _, _, results = events.generate_evion_region_events()
        self.assertFalse(results["Bay Area"]["has_events"])
        self.assertFalse(results["New York"]["has_events"])

    def test_visibility_ai_filter_deduplication_and_tomorrow_window_are_preserved(self):
        self.feed(
            public=[
                public_event("valid", "SF"),
                public_event("hidden", "SF", admin_hidden=True),
                public_event("today", "SF", event_date="2030-01-02"),
                public_event("past", "SF", event_date="2030-01-01"),
                public_event("later", "SF", event_date="2030-02-01"),
                public_event("social", "SF", title="Chess meetup", category="Social"),
            ],
            discovered=[
                discovered_event("duplicate", "SF", url="https://evion.app/events/valid"),
                discovered_event("removed", "SF"),
                discovered_event("tagged", "SF", title="Builder workshop", category="ai_tech"),
            ],
            hidden=["https://lu.ma/removed"],
        )
        _, _, results = events.generate_evion_region_events()
        agenda = results["Bay Area"]["formatted"]
        self.assertEqual(agenda.count("https://evion.app/events/valid"), 1)
        self.assertIn("Builder workshop", agenda)
        for slug in ("hidden", "today", "past", "later", "social", "removed", "duplicate"):
            self.assertNotIn(f"AI meetup {slug}", agenda)
        self.assertNotIn("Chess meetup", agenda)

    def test_city_aliases_and_street_names_are_classified_consistently(self):
        cases = {
            "SF": "Bay Area", "Bay Area": "Bay Area", "Silicon Valley": "Bay Area",
            "NYC": "New York", "Staten Island, NY": "New York",
            "100 Washington Street, San Francisco, CA": "Bay Area",
            "Washington Square, New York, NY": "New York",
            "Oakland, CA": "Bay Area", "Seattle, Washington": "Pacific Northwest",
            "Queensland, Australia": "Other", "Nycamp, France": "Other",
            "Online": "Online", "Location TBD": "Other",
        }
        for location, region in cases.items():
            with self.subTest(location=location):
                self.assertEqual(events._classify_event_region(location), region)

    def test_one_scrape_populates_both_regions_and_combined_views(self):
        self.feed(public=[public_event("bay", "Bay Area"), public_event("ny", "New York")])
        state = State({"luma_region_results": {"New York": {"formatted": "Other source", "has_events": True}}})
        with patch.object(events.st, "session_state", state):
            self.assertTrue(events._scrape_evion_region_to_state("Bay Area", 8))
            self.assertEqual(set(state["evion_region_results"]), {"Bay Area", "New York"})
            for region, slug in (("Bay Area", "bay"), ("New York", "ny")):
                self.assertIn(f"AI meetup {slug}", state["region_combined_events"][region])
            self.assertEqual(state["luma_region_results"]["New York"]["formatted"], "Other source")

    def test_prepare_uses_evion_for_the_selected_region_without_publishing(self):
        self.feed(public=[public_event("bay", "Bay Area"), public_event("ny", "New York")])
        image = Mock(return_value=(True, {"bytes": b"generated image"}, None))
        for region, own, other in (("Bay Area", "bay", "ny"), ("New York", "ny", "bay")):
            with self.subTest(region=region), patch.object(events.st, "session_state", State()) as state, \
                 patch.object(events, "_scrape_luma_region_to_state", return_value=False), \
                 patch.object(events, "_scrape_cerebral_valley_region_to_state", return_value=False), \
                 patch.object(events, "_scrape_meetup_region_to_state", return_value=False), \
                 patch.object(events_preparation.services, "post_to_linkedin") as publish:
                run = events_preparation.run_pipeline(
                    region, 8, state, events._scrape_region_for_publishing,
                    events.generate_organized_events, image, Mock(),
                    prepare_agenda=events._prepare_region_agenda,
                )
                self.assertEqual(run["status"], "prepared")
                self.assertIn(f"AI meetup {own}", run["text"])
                self.assertNotIn(f"AI meetup {other}", run["text"])
                self.assertIn(run["text"], image.call_args.args[0])
                publish.assert_not_called()

    def test_evion_button_updates_both_workspaces_in_the_same_run(self):
        self.feed(public=[public_event("bay", "Bay Area"), public_event("ny", "New York")])
        with patch.object(events, "_auto_save_results", return_value=None), \
             patch.object(events_preparation.services, "post_to_linkedin") as publish:
            app = AppTest.from_string("import events\nevents.main()")
            app.run()
            next(button for button in app.button if button.label == "Scrape Evion Bay Area").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.session_state.evion_region_results["Bay Area"]["has_events"])
            self.assertTrue(app.session_state.evion_region_results["New York"]["has_events"])
            visible_markdown = "\n".join(item.value for item in app.markdown)
            self.assertIn("AI meetup bay", visible_markdown)
            self.assertIn("AI meetup ny", visible_markdown)
            publish.assert_not_called()


if __name__ == "__main__":
    unittest.main()
