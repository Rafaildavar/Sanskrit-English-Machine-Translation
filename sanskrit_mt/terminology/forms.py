from collections import defaultdict
from dataclasses import dataclass

import regex
from indic_transliteration import sanscript

from ..corpus import normalize

WORD = regex.compile(r"\p{L}[\p{L}\p{M}]*")


@dataclass(frozen=True, slots=True)
class Use:
    lemma: str
    start: int
    end: int
    form: str


class Forms:
    def __init__(self, lemmas: dict):
        lookup = defaultdict(set)
        for lemma, specification in lemmas.items():
            for form in specification["forms"]:
                iast = normalize(form).casefold()
                lookup[iast].add(lemma)
                deva = sanscript.transliterate(iast, sanscript.IAST, sanscript.DEVANAGARI)
                lookup[deva].add(lemma)
        self.lookup = {form: sorted(lemmas) for form, lemmas in lookup.items()}

    def find(self, source: str):
        for token in WORD.finditer(source):
            form = token.group()
            for lemma in self.lookup.get(form.casefold(), ()):
                yield Use(lemma, token.start(), token.end(), form)


def equivalent_pattern(phrases: list[str]):
    escaped = [regex.escape(normalize(phrase).casefold()) for phrase in phrases if normalize(phrase)]
    if not escaped:
        raise ValueError("A sense needs at least one English equivalent")
    return regex.compile(r"(?<![\p{L}\p{M}\p{N}])(?:" + "|".join(escaped) + r")(?![\p{L}\p{M}\p{N}])")
