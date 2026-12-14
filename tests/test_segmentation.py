import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import segmentation
from src.segmentation import (
    _code_double_coherent,
    _filtrer_petits_candidats,
    _projection_code_double,
    _projection_numero_avant_lettre,
)


class CodeDoubleTests(unittest.TestCase):
    def test_accepts_two_aligned_characters_with_similar_dimensions(self):
        code = [(238, 22, 23, 20), (267, 22, 23, 20)]

        self.assertTrue(_code_double_coherent(code))

    def test_rejects_touching_split_components_as_two_characters(self):
        code = [(262, 32, 11, 19), (273, 28, 23, 20)]

        self.assertFalse(_code_double_coherent(code))

    def test_accepts_touching_characters_with_similar_dimensions(self):
        code = [(148, 39, 12, 21), (160, 39, 11, 21)]

        self.assertTrue(_code_double_coherent(code))

    def test_filters_small_noise_relative_to_character_height(self):
        boites = [
            (10, 20, 12, 20),
            (30, 20, 12, 20),
            (50, 20, 12, 20),
            (70, 20, 12, 20),
            (90, 20, 12, 20),
            (115, 28, 4, 10),
        ]

        self.assertEqual(_filtrer_petits_candidats(boites), boites[:5])

    @patch("src.segmentation.trouver_chiffres_bande")
    @patch("src.segmentation.trouver_chiffres")
    def test_uses_coherent_band_candidate_to_restore_second_code_digit(
        self, trouver_chiffres_mock, trouver_chiffres_bande_mock
    ):
        numeros = [(x, 20, 15, 20) for x in (10, 30, 50, 70, 90)]
        code = [(200, 20, 15, 20)]
        trouver_chiffres_mock.return_value = numeros + code
        trouver_chiffres_bande_mock.return_value = (
            numeros + [(200, 20, 15, 20), (225, 20, 15, 20)],
            None,
        )

        resultat, raison = segmentation.segmenter(np.zeros((60, 260, 3), dtype=np.uint8))

        self.assertEqual(len(resultat[0]), 5)
        self.assertEqual(len(resultat[2]), 2)
        self.assertEqual(raison, "ok")

    @patch("src.segmentation.separer_zones", return_value=None)
    @patch("src.segmentation.trouver_chiffres_bande")
    def test_uses_right_edge_pair_when_band_grouping_misses_it(
        self, trouver_chiffres_bande_mock, _separer_zones_mock
    ):
        numeros = [(x, 20, 15, 20) for x in (10, 30, 50, 70, 90)]
        boites = numeros + [(148, 39, 12, 21), (160, 39, 11, 21)]
        trouver_chiffres_bande_mock.return_value = (boites, None)

        zones = segmentation._alternative_code_double(
            np.zeros((60, 192, 3), dtype=np.uint8),
            numeros,
            (95, 160),
            [(160, 20, 15, 20)],
        )

        self.assertIsNotNone(zones)
        self.assertEqual(len(zones[2]), 2)

    @patch("src.segmentation.binariser")
    def test_projection_restores_two_digits_inside_existing_code_candidate(
        self, binariser_mock
    ):
        plaque = np.zeros((60, 193, 3), dtype=np.uint8)
        binaire = np.zeros((60, 193), dtype=np.uint8)
        binaire[22:44, 147:163] = 255
        binaire[22:44, 166:185] = 255
        binariser_mock.return_value = binaire

        code = _projection_code_double(
            plaque, (90, 154), [(154, 22, 31, 22)], (22, 44), []
        )

        self.assertEqual([boite[0] for boite in code], [147, 166])

    @patch("src.segmentation.binariser")
    def test_projection_uses_right_digit_anchor_for_narrow_code_candidate(
        self, binariser_mock
    ):
        plaque = np.zeros((60, 330, 3), dtype=np.uint8)
        binaire = np.zeros((60, 330), dtype=np.uint8)
        binaire[29:56, 246:260] = 255
        binaire[29:56, 280:287] = 255
        binariser_mock.return_value = binaire

        code = _projection_code_double(
            plaque,
            (180, 216),
            [(216, 32, 5, 20)],
            (29, 56),
            [(271, 32, 13, 22)],
        )

        self.assertEqual([boite[0] for boite in code], [246, 280])

    @patch("src.segmentation.binariser")
    @patch("src.segmentation.trouver_chiffres_bande", return_value=None)
    def test_projection_recovers_two_narrow_digits_without_band_candidates(
        self, _trouver_chiffres_bande_mock, binariser_mock
    ):
        plaque = np.zeros((60, 180, 3), dtype=np.uint8)
        binaire = np.zeros((60, 180), dtype=np.uint8)
        binaire[20:44, 100:110] = 255
        binaire[20:44, 117:128] = 255
        binariser_mock.return_value = binaire
        numero = [(x, 22, 10, 20) for x in (10, 30, 50, 70)]
        code = [(106, 22, 14, 19)]

        zones = segmentation._alternative_code_double(
            plaque, numero, (80, 106), code
        )

        self.assertIsNotNone(zones)
        self.assertEqual([boite[0] for boite in zones[2]], [100, 117])

    @patch("src.segmentation.binariser")
    @patch("src.segmentation.trouver_chiffres_bande", return_value=None)
    @patch("src.segmentation.separer_zones")
    @patch("src.segmentation.trouver_chiffres")
    def test_recovers_missing_number_digit_in_clear_projection_gap(
        self,
        trouver_chiffres_mock,
        separer_zones_mock,
        _trouver_chiffres_bande_mock,
        binariser_mock,
    ):
        numero = [(x, 22, 10, 20) for x in (10, 30, 50, 90)]
        code = [(140, 22, 10, 20)]
        trouver_chiffres_mock.return_value = numero + code
        separer_zones_mock.return_value = (
            numero,
            (100, 120),
            code,
        )
        binaire = np.zeros((60, 180), dtype=np.uint8)
        binaire[20:44, 72:81] = 255
        binariser_mock.return_value = binaire

        resultat, raison = segmentation.segmenter(
            np.zeros((60, 180, 3), dtype=np.uint8)
        )

        self.assertEqual(len(resultat[0]), 5)
        self.assertEqual(raison, "ok")

    @patch("src.segmentation.binariser")
    def test_projection_recovers_digit_touching_the_letter_zone(
        self, binariser_mock
    ):
        plaque = np.zeros((60, 180, 3), dtype=np.uint8)
        binaire = np.zeros((60, 180), dtype=np.uint8)
        binaire[21:44, 76:88] = 255
        binaire[21:44, 92:104] = 255
        binariser_mock.return_value = binaire
        numero = [(x, 21, 10, 23) for x in (31, 43, 55, 67)]

        result = _projection_numero_avant_lettre(
            plaque, numero, (76, 147), (21, 44)
        )

        self.assertEqual(result[0], (77, 21, 11, 23))
        self.assertEqual(result[1], (88, 147))

    @patch("src.segmentation.binariser")
    def test_projection_rejects_single_component_at_letter_boundary(
        self, binariser_mock
    ):
        plaque = np.zeros((60, 180, 3), dtype=np.uint8)
        binaire = np.zeros((60, 180), dtype=np.uint8)
        binaire[21:44, 76:88] = 255
        binariser_mock.return_value = binaire
        numero = [(x, 21, 10, 23) for x in (31, 43, 55, 67)]

        result = _projection_numero_avant_lettre(
            plaque, numero, (76, 147), (21, 44)
        )

        self.assertIsNone(result)

    @patch("src.segmentation.binariser")
    def test_projection_accepts_strong_tightly_spaced_pair_at_left_anchor(
        self, binariser_mock
    ):
        plaque = np.zeros((60, 193, 3), dtype=np.uint8)
        binaire = np.zeros((60, 193), dtype=np.uint8)
        binaire[22:44, 147:163] = 255
        binaire[22:44, 166:185] = 255
        binariser_mock.return_value = binaire

        code = _projection_code_double(
            plaque,
            (76, 154),
            [(154, 26, 8, 17)],
            (22, 44),
            [(154, 26, 8, 17)],
        )

        self.assertEqual([boite[0] for boite in code], [147, 166])

    @patch("src.segmentation.binariser")
    def test_projection_rejects_small_strokes_and_left_only_anchor(
        self, binariser_mock
    ):
        plaque = np.zeros((60, 227, 3), dtype=np.uint8)
        binaire = np.zeros((60, 227), dtype=np.uint8)
        binaire[20:41, 183:191] = 255
        binaire[20:41, 211:217] = 255
        binariser_mock.return_value = binaire

        code = _projection_code_double(
            plaque, (100, 175), [(175, 20, 42, 21)], (20, 41), []
        )

        self.assertIsNone(code)

        binaire = np.zeros((60, 330), dtype=np.uint8)
        binaire[29:56, 246:260] = 255
        binaire[29:56, 280:287] = 255
        binariser_mock.return_value = binaire
        code = _projection_code_double(
            np.zeros((60, 330, 3), dtype=np.uint8),
            (180, 216),
            [(216, 32, 5, 20)],
            (29, 56),
            [(246, 32, 13, 22)],
        )

        self.assertIsNone(code)


if __name__ == "__main__":
    unittest.main()
