from __future__ import annotations

from .numbers import norm_text, number_to_words_ru, number_vocabulary


class WordTokenizer:
    """Tiny word-level tokenizer for Russian number phrases."""

    def __init__(self) -> None:
        self.blank = "<blank>"
        self.id2tok = [self.blank] + number_vocabulary()
        self.tok2id = {token: idx for idx, token in enumerate(self.id2tok)}
        self.blank_id = 0

    @property
    def vocab_size(self) -> int:
        return len(self.id2tok)

    def encode(self, text: str) -> list[int]:
        return [self.tok2id[word] for word in norm_text(text).split()]

    def encode_number(self, number: int) -> tuple[int, ...]:
        return tuple(self.encode(number_to_words_ru(int(number))))

    def decode_ctc_ids(self, ids: list[int] | tuple[int, ...]) -> str:
        words: list[str] = []
        previous = None

        for token_id in ids:
            token_id = int(token_id)

            if token_id == self.blank_id:
                previous = token_id
                continue
            if token_id == previous:
                previous = token_id
                continue

            words.append(self.id2tok[token_id])
            previous = token_id

        return " ".join(words)
