"""Tests for the local adaptation model wiring.

These tests are network-free and run without torch/transformers installed: they only
exercise the pure-Python format helper and the graceful fallback path (no trained model
present -> the app falls back to the HuggingFace API).
"""
import os
import unittest

from backend.model_adapter import build_adapter_input, model_is_available, try_adapt_local


class TestAdapter(unittest.TestCase):

    def test_input_format_matches_contract(self):
        s = build_adapter_input("linkedin", "Hello world", ["ai", "ml"])
        self.assertEqual(s, "adapt to linkedin | keywords: ai, ml | post: Hello world")

    def test_input_format_handles_empty_keywords(self):
        s = build_adapter_input("x", "Post text", [])
        self.assertEqual(s, "adapt to x | keywords:  | post: Post text")

    def test_invalid_platform_returns_none(self):
        # Unknown platform must fall back (None), never crash.
        self.assertIsNone(try_adapt_local("facebook", "Hello", ["ai"]))

    def test_fallback_when_no_model_present(self):
        # With no trained model pasted in, local adaptation returns None so adapt_post()
        # falls back to the HuggingFace API (original behaviour).
        os.environ["USE_LOCAL_ADAPTER"] = "auto"
        if not model_is_available():
            self.assertIsNone(try_adapt_local("linkedin", "Hello", ["ai"]))


if __name__ == "__main__":
    unittest.main()
