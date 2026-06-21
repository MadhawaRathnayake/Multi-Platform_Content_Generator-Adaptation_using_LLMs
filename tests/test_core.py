"""Core tests: keyword extraction and the generation / adaptation control flow.

Network-free: the LLM call (generate_text) and the local adapter (try_adapt_local) are
mocked, so these run without a HuggingFace token, LM Studio, or a trained model present.
"""
import unittest
from unittest.mock import patch

from backend.nlp_module import extract_keywords


class TestContentGenerator(unittest.TestCase):

    def test_nlp_keyword_extraction(self):
        text = "Artificial Intelligence is transforming software engineering and data science."
        keywords = extract_keywords(text)
        self.assertTrue(len(keywords) > 0)
        self.assertTrue(any("Intelligence" in k or "Artificial" in k for k in keywords))

    @patch("backend.model_adapter.try_adapt_local", return_value=None)
    @patch("backend.ai_module.generate_text", return_value="MOCKED POST")
    def test_generation_and_fallback_adaptation(self, mock_gen, mock_local):
        from backend.ai_module import generate_base_post, adapt_post
        # Base post comes straight from the configured LLM backend.
        self.assertEqual(generate_base_post("AI", "Professional", "Developers"), "MOCKED POST")
        # With the local model disabled (mocked to None), adaptation falls back to the LLM.
        self.assertEqual(adapt_post("linkedin", "base post", ["AI", "ML"]), "MOCKED POST")
        self.assertTrue(mock_gen.called)

    def test_invalid_platform(self):
        from backend.ai_module import adapt_post
        self.assertEqual(adapt_post("facebook", "base", ["AI"]), "Invalid platform")


if __name__ == "__main__":
    unittest.main()
