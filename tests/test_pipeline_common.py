from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pipeline_common import (  # noqa: E402
    BriefValidationError,
    SchemaValidationError,
    canonical_json,
    count_words,
    parse_brief,
    read_yaml,
    validate_against_schema,
)


class CountWordsTests(unittest.TestCase):
    def test_count_words_excludes_frontmatter_h1_sources_and_citations(self) -> None:
        markdown = (
            "---\n"
            "title: ignored\n"
            "---\n"
            "# Title\n"
            "\n"
            "Первое [S1] слово.\n"
            "\n"
            "## Источники\n"
            "\n"
            "- [S1] Источник\n"
        )
        self.assertEqual(count_words(markdown), 2)


class BriefParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.limits = read_yaml(ROOT / "config" / "limits.yaml")
        self.brief_text = (ROOT / "tests" / "fixtures" / "brief-01.md").read_text(
            encoding="utf-8"
        )

    def test_fixture_brief_parses_and_returns_metadata(self) -> None:
        metadata = parse_brief(self.brief_text, self.limits)
        self.assertEqual(metadata["brief_id"], "brief-01")
        self.assertEqual(metadata["brief_version"], "1.0")
        self.assertEqual(metadata["word_count"], {"min": 700, "max": 900})
        self.assertEqual(len(metadata["sources"]), 3)

    def test_brief_word_count_must_be_within_allowed_limits(self) -> None:
        profile_brief = self.brief_text.replace(
            "  min: 700\n  max: 900", "  min: 80\n  max: 160"
        )
        metadata = parse_brief(profile_brief, self.limits)
        self.assertEqual(metadata["word_count"], {"min": 80, "max": 160})

        broken = self.brief_text.replace(
            "  min: 700\n  max: 900", "  min: 10\n  max: 20"
        )
        with self.assertRaises(BriefValidationError):
            parse_brief(broken, self.limits)

    def test_brief_without_frontmatter_is_rejected(self) -> None:
        with self.assertRaises(BriefValidationError):
            parse_brief("# Только заголовок\n", self.limits)


class SchemaAndCanonicalizationTests(unittest.TestCase):
    def test_date_time_format_is_checked(self) -> None:
        schema = {"type": "string", "format": "date-time"}
        validate_against_schema("2026-12-17T13:00:00Z", schema, "timestamp")
        with self.assertRaises(SchemaValidationError):
            validate_against_schema("2026-13-45T99:00:00Z", schema, "timestamp")

    def test_canonical_json_is_sorted_compact_and_keeps_unicode(self) -> None:
        self.assertEqual(
            canonical_json({"b": 1, "a": "ё"}),
            '{"a":"ё","b":1}',
        )


if __name__ == "__main__":
    unittest.main()
