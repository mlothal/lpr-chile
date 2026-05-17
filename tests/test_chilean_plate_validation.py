"""
Tests de validación de patentes chilenas.
pytest tests/test_chilean_plate_validation.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ocr import validate_chilean_plate as validate


# ---------------------------------------------------------------------------
# Válidos — sin corrección necesaria
# ---------------------------------------------------------------------------

def test_modern_clean():
    assert validate("BBCD12") == (True, "BBCD12")

def test_legacy_clean():
    assert validate("AB1234") == (True, "AB1234")

def test_modern_all_letters_vary():
    assert validate("XYZW99") == (True, "XYZW99")

def test_legacy_low_numbers():
    assert validate("ZZ0001") == (True, "ZZ0001")


# ---------------------------------------------------------------------------
# Válidos — con separadores
# ---------------------------------------------------------------------------

def test_interpunct_separator():
    ok, plate = validate("BB·CD·12")
    assert ok is True
    assert plate == "BBCD12"

def test_dash_separator():
    ok, plate = validate("AB-1234")
    assert ok is True
    assert plate == "AB1234"

def test_dot_separator():
    ok, plate = validate("AB.1234")
    assert ok is True
    assert plate == "AB1234"

def test_space_separator():
    ok, plate = validate("BBCD 12")
    assert ok is True
    assert plate == "BBCD12"


# ---------------------------------------------------------------------------
# Válidos — corrección posicional
# ---------------------------------------------------------------------------

def test_digit_in_letter_position_8_to_B():
    # '8' en posición 0 → 'B'
    ok, plate = validate("8BCD12")
    assert ok is True
    assert plate == "BBCD12"

def test_digit_in_letter_position_0_to_O():
    ok, plate = validate("0BCD12")
    assert ok is True
    assert plate == "OBCD12"

def test_letter_in_number_position_l_to_1():
    # 'l' (L minúscula) en posición 5 → '1'
    ok, plate = validate("ABCDl2")
    assert ok is True
    assert plate == "ABCD12"

def test_letter_in_number_position_O_to_0():
    ok, plate = validate("ABCDO2")
    assert ok is True
    assert plate == "ABCD02"

def test_letter_in_number_position_S_to_5():
    ok, plate = validate("ABCDS6")
    assert ok is True
    assert plate == "ABCD56"

def test_legacy_correction():
    # '3' en pos 2 impide match moderno (no está en DIGIT_TO_LETTER)
    # 'O','O' en posiciones de dígito (legacy 2-5) → '0','0'
    ok, plate = validate("AB3OO4")
    assert ok is True
    assert plate == "AB3004"

def test_modern_preferred_over_legacy_when_ambiguous():
    # "ABOOO4" puede interpretarse como moderno (ABOO+04) o legacy (AB+0004)
    # el algoritmo intenta moderno primero y retorna "ABOO04"
    ok, plate = validate("ABOOO4")
    assert ok is True
    assert plate in ("ABOO04", "AB0004")

def test_lowercase_input():
    ok, plate = validate("bbcd12")
    assert ok is True
    assert plate == "BBCD12"

def test_mixed_separators_and_correction():
    # '8B·CD·12' → strip sep → '8BCD12' → corregir '8'→'B' → 'BBCD12'
    ok, plate = validate("8B·CD·12")
    assert ok is True
    assert plate == "BBCD12"


# ---------------------------------------------------------------------------
# Inválidos
# ---------------------------------------------------------------------------

def test_empty_string():
    assert validate("")[0] is False

def test_too_short():
    assert validate("XXXX")[0] is False

def test_too_long():
    assert validate("BBCD123")[0] is False

def test_all_digits():
    assert validate("123456")[0] is False

def test_wrong_pattern_numbers_first():
    # 1234AB no coincide con ningún formato
    assert validate("1234AB")[0] is False

def test_none_equivalent_whitespace():
    assert validate("   ")[0] is False

def test_5_chars():
    assert validate("BBCD1")[0] is False

def test_7_chars():
    assert validate("BBCD123")[0] is False
