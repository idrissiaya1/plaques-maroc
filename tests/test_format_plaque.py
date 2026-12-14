import unittest

from src.format_plaque import formater_plaque, verifier_coherence


class FormatPlaqueTests(unittest.TestCase):
    def test_formate_triplet(self):
        self.assertEqual(formater_plaque("75876", "أ", "40"), "75876 | أ | 40")

    def test_marks_missing_values(self):
        self.assertEqual(formater_plaque("", "", ""), "? | ? | ?")

    def test_accepts_valid_shapes(self):
        self.assertTrue(verifier_coherence("75876", "أ", "40"))
        self.assertTrue(verifier_coherence("5940", "ب", "1"))
        self.assertTrue(verifier_coherence("12345", "ك", "89"))

    def test_rejects_invalid_shapes(self):
        invalid = [
            ("123456", "أ", "40"),
            ("75876", "أب", "40"),
            ("75876", "?", "40"),
            ("75876", "ج", "40"),
            ("75876", "أ", "123"),
            ("75876", "أ", "0"),
            ("75876", "أ", "90"),
            ("75876", "أ", "01"),
            ("", "أ", "40"),
        ]
        for values in invalid:
            with self.subTest(values=values):
                self.assertFalse(verifier_coherence(*values))


if __name__ == "__main__":
    unittest.main()
