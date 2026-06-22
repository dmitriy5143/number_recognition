from __future__ import annotations

import re
from functools import lru_cache

UNITS_MASC = {
    1: "один",
    2: "два",
    3: "три",
    4: "четыре",
    5: "пять",
    6: "шесть",
    7: "семь",
    8: "восемь",
    9: "девять",
}

UNITS_FEM = {
    1: "одна",
    2: "две",
    3: "три",
    4: "четыре",
    5: "пять",
    6: "шесть",
    7: "семь",
    8: "восемь",
    9: "девять",
}

TEENS = {
    10: "десять",
    11: "одиннадцать",
    12: "двенадцать",
    13: "тринадцать",
    14: "четырнадцать",
    15: "пятнадцать",
    16: "шестнадцать",
    17: "семнадцать",
    18: "восемнадцать",
    19: "девятнадцать",
}

TENS = {
    20: "двадцать",
    30: "тридцать",
    40: "сорок",
    50: "пятьдесят",
    60: "шестьдесят",
    70: "семьдесят",
    80: "восемьдесят",
    90: "девяносто",
}

HUNDREDS = {
    100: "сто",
    200: "двести",
    300: "триста",
    400: "четыреста",
    500: "пятьсот",
    600: "шестьсот",
    700: "семьсот",
    800: "восемьсот",
    900: "девятьсот",
}

THOUSAND_FORMS = {"тысяча", "тысячи", "тысяч"}


def norm_text(text: str) -> str:
    text = str(text).lower().strip().replace("ё", "е")
    text = re.sub(r"[^а-я\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def triplet_to_words(number: int, gender: str = "masc") -> list[str]:
    if not 1 <= number <= 999:
        raise ValueError("triplet must be in [1, 999]")

    words: list[str] = []
    hundreds = number // 100 * 100
    rest = number % 100

    if hundreds:
        words.append(HUNDREDS[hundreds])

    if rest == 0:
        return words

    if 10 <= rest <= 19:
        words.append(TEENS[rest])
        return words

    tens = rest // 10 * 10
    unit = rest % 10

    if tens:
        words.append(TENS[tens])

    if unit:
        units = UNITS_FEM if gender == "fem" else UNITS_MASC
        words.append(units[unit])

    return words


def thousand_form(high: int) -> str:
    if not 1 <= high <= 999:
        raise ValueError("thousands group must be in [1, 999]")

    last_two = high % 100
    last = high % 10

    if 11 <= last_two <= 14:
        return "тысяч"
    if last == 1:
        return "тысяча"
    if 2 <= last <= 4:
        return "тысячи"
    return "тысяч"


@lru_cache(maxsize=None)
def number_to_words_ru(number: int) -> str:
    number = int(number)
    if not 1000 <= number <= 999_999:
        raise ValueError("number must be in [1000, 999999]")

    high = number // 1000
    low = number % 1000

    words = triplet_to_words(high, gender="fem")
    words.append(thousand_form(high))

    if low > 0:
        words.extend(triplet_to_words(low, gender="masc"))

    return " ".join(words)


def build_triplet_reverse() -> dict[str, int]:
    reverse = {"": 0}
    for number in range(1, 1000):
        reverse[" ".join(triplet_to_words(number, "masc"))] = number
        reverse[" ".join(triplet_to_words(number, "fem"))] = number
    return reverse


REV_TRIPLET = build_triplet_reverse()


def parse_triplet(words: list[str]) -> int | None:
    return REV_TRIPLET.get(norm_text(" ".join(words)))


def parse_number_words_ru(text: str) -> int | None:
    text = norm_text(text)
    if not text:
        return None

    words = text.split()
    thousand_positions = [idx for idx, word in enumerate(words) if word in THOUSAND_FORMS]

    if len(thousand_positions) != 1:
        return None

    split_at = thousand_positions[0]
    high_words = words[:split_at]
    low_words = words[split_at + 1 :]

    high = parse_triplet(high_words)
    if high is None or high < 1:
        return None

    low = 0
    if low_words:
        low = parse_triplet(low_words)
        if low is None:
            return None

    number = high * 1000 + low
    if 1000 <= number <= 999_999:
        return number
    return None


def number_vocabulary() -> list[str]:
    vocab = set()
    for mapping in (UNITS_MASC, UNITS_FEM, TEENS, TENS, HUNDREDS):
        vocab.update(mapping.values())
    vocab.update(THOUSAND_FORMS)
    return sorted(vocab)
