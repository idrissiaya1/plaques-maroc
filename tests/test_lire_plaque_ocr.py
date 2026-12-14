import unittest
from unittest.mock import patch

import numpy as np

from src.lire_plaque import extraire_zone_lettre, lire_chiffres, lire_lettre


class VoteReader:
    def __init__(self):
        self.read_count = 0
        self.last_text = ""

    def readtext(self, image, **kwargs):
        self.read_count += 1
        if self.read_count == 1:
            self.last_text = "46"
        else:
            self.last_text = ("46", "40", "40", "46", "40")[
                self.read_count - 2
            ]
        box = ((0, 0), (1, 0), (1, 1), (0, 1))
        return [(box, self.last_text, 0.8)]

    def recognize(self, image, **kwargs):
        box = ((0, 0), (1, 0), (1, 1), (0, 1))
        return [(box, self.last_text, 0.8)]


class LetterReader:
    def __init__(self, letter):
        self.letter = letter

    def recognize(self, image, **kwargs):
        box = ((0, 0), (1, 0), (1, 1), (0, 1))
        return [(box, self.letter, 0.8)]


class LireChiffresTests(unittest.TestCase):
    def test_without_expected_length_keeps_direct_reading(self):
        reader = VoteReader()
        zone = np.arange(64, dtype=np.uint8).reshape((8, 8))

        result = lire_chiffres(reader, zone, longueur_max=2)

        self.assertEqual(result, "46")
        self.assertEqual(reader.read_count, 1)

    def test_segmentation_length_uses_preprocessing_consensus(self):
        reader = VoteReader()
        zone = np.arange(64, dtype=np.uint8).reshape((8, 8))

        result = lire_chiffres(
            reader, zone, longueur_max=2, longueur_attendue=2
        )

        self.assertEqual(result, "40")


class ExtraireZoneLettreTests(unittest.TestCase):
    def test_reads_standard_letter_missing_from_previous_allowlist(self):
        zone = np.zeros((8, 8), dtype=np.uint8)

        self.assertEqual(lire_lettre(LetterReader("ك"), zone), "ك")

    def test_rejects_arabic_letter_not_used_on_standard_plates(self):
        zone = np.zeros((8, 8), dtype=np.uint8)

        self.assertEqual(lire_lettre(LetterReader("ج"), zone), "")

    def test_uses_fallback_when_detected_letter_crop_is_too_far_right(self):
        plaque = np.zeros((63, 354, 3), dtype=np.uint8)
        plaque[:, 219:261] = 127
        segmentation = ([], (254, 300), [], (19, 48))

        with patch(
            "src.lire_plaque.trouver_lettre",
            side_effect=[(269, 17, 29, 33), (247, 17, 9, 33)],
        ) as trouver_lettre_mock:
            result = extraire_zone_lettre(plaque, segmentation)

        expected = plaque[17:50, 247:256]
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(trouver_lettre_mock.call_count, 2)

    def test_keeps_letter_crop_when_it_is_not_too_far_right(self):
        plaque = np.zeros((63, 193, 3), dtype=np.uint8)
        plaque[19:46, 119:142] = 127
        segmentation = ([], (88, 147), [], (19, 46))

        with patch(
            "src.lire_plaque.trouver_lettre",
            return_value=(119, 19, 23, 27),
        ):
            result = extraire_zone_lettre(plaque, segmentation)

        expected = plaque[19:46, 119:142]
        np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
