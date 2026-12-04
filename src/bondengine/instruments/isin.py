"""ISIN check digit (ISO 6166, Luhn over the base-36 expansion)."""
import re

_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


def check_digit(body: str) -> int:
    digits = "".join(str(int(ch, 36)) for ch in body)
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch) * (2 if i % 2 == 0 else 1)
        total += n // 10 + n % 10
    return (10 - total % 10) % 10


def is_valid_isin(isin: str) -> bool:
    return bool(_PATTERN.fullmatch(isin)) and check_digit(isin[:11]) == int(isin[11])
