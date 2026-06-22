import pytest

from number_recognition.numbers import number_to_words_ru, parse_number_words_ru
from number_recognition.tokenizer import WordTokenizer


@pytest.mark.parametrize(
    ("number", "spoken"),
    [
        (1000, "одна тысяча"),
        (2001, "две тысячи один"),
        (10101, "десять тысяч сто один"),
        (80484, "восемьдесят тысяч четыреста восемьдесят четыре"),
        (139473, "сто тридцать девять тысяч четыреста семьдесят три"),
        (999999, "девятьсот девяносто девять тысяч девятьсот девяносто девять"),
    ],
)
def test_number_to_words(number, spoken):
    assert number_to_words_ru(number) == spoken


@pytest.mark.parametrize("number", [1000, 1001, 1159, 80484, 139473, 992597, 999999])
def test_roundtrip_number_parser(number):
    assert parse_number_words_ru(number_to_words_ru(number)) == number


@pytest.mark.parametrize(
    "text",
    [
        "",
        "сто",
        "один",
        "тысяча",
        "одна тысяча тысяча",
        "девятьсот девяносто девять",
    ],
)
def test_parser_rejects_out_of_spec_phrases(text):
    assert parse_number_words_ru(text) is None


def test_tokenizer_matches_notebook_vocab_size():
    tokenizer = WordTokenizer()
    assert tokenizer.blank_id == 0
    assert tokenizer.vocab_size == 42

    phrase = number_to_words_ru(139473)
    ids = tokenizer.encode(phrase)
    assert tokenizer.decode_ctc_ids(ids) == phrase
