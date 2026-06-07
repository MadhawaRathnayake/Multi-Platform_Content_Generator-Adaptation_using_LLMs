import unittest
from unittest.mock import patch, MagicMock
from backend.nlp_module import extract_keywords
from backend.ai_module import generate_base_post, adapt_post

class TestContentGenerator(unittest.TestCase):

    def test_nlp_keyword_extraction(self):
        print("\nTesting NLP Keyword Extraction...")
        text = "Artificial Intelligence is transforming the future of software engineering and data science."
        keywords = extract_keywords(text)
        print(f"Extracted Keywords: {keywords}")
        self.assertTrue(len(keywords) > 0)
        # Check if some expected words are likely there (SpaCy might vary but 'Intelligence' or 'Artificial Intelligence' usually appears)
        self.assertTrue(any("Intelligence" in k or "Artificial" in k for k in keywords))

    @patch('backend.ai_module.client.text_generation')
    def test_ai_generation_flow(self, mock_gen):
        print("Testing AI Generation Flow (Mocked)...")
        # Mocking HuggingFace response
        mock_gen.return_value = "This is a mocked social media post about AI."
        
        base_post = generate_base_post("AI", "Professional", "Developers")
        print(f"Base Post: {base_post}")
        self.assertEqual(base_post, "This is a mocked social media post about AI.")
        
        adapted = adapt_post("linkedin", base_post, ["AI", "Innovation"])
        print(f"Adapted Post (LinkedIn): {adapted}")
        self.assertEqual(adapted, "This is a mocked social media post about AI.")

if __name__ == "__main__":
    unittest.main()
