from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..config import read_json
from ..corpus import Corpus, model_source, normalize
from .forms import Forms, Use, equivalent_pattern

CONTEXT = {"ngram_range": (3, 5), "neighbors": 5, "min_similarity": 0.10, "min_votes": 2, "min_share": 0.60}


def context_text(source: str, start: int, end: int) -> str:
    return model_source(source[:start] + " " + source[end:])[0]


class Lexicon:
    def __init__(self, path, corpus: Corpus):
        data = read_json(path)
        self.lemmas = data["lemmas"]
        if not self.lemmas:
            raise ValueError("Expected a manually verified lexicon")
        self.forms = Forms(self.lemmas)
        self.patterns = {}
        for lemma, specification in self.lemmas.items():
            forms = {normalize(form).casefold() for form in specification["forms"]} | {lemma.casefold()}
            senses = specification["senses"]
            if len(senses) < 2:
                raise ValueError(f"{lemma} requires two distinct verified senses")
            self.patterns[lemma] = {
                sense: equivalent_pattern([
                    item for item in phrases if normalize(item).casefold() not in forms
                ])
                for sense, phrases in senses.items()
            }

        self.evidence = defaultdict(list)
        seen = set()
        prefix = f"{corpus.revision}:train:"
        with closing(corpus.connect()) as conn:
            for entry in data["evidence"]:
                identifier = entry["id"]
                if not identifier.startswith(prefix):
                    raise ValueError(f"Evidence is not in pinned train: {identifier}")
                index = int(identifier.removeprefix(prefix))
                row = conn.execute(
                    "SELECT sanskrit FROM examples WHERE split='train' AND eligible_train=1 AND row_idx=?",
                    (index,),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Evidence is excluded from train: {identifier}")
                source = normalize(row["sanskrit"])
                lemma, sense = entry["lemma"], entry["sense"]
                if sense not in self.patterns.get(lemma, {}):
                    raise ValueError(f"Unrecognized sense for {lemma}: {sense}")
                key = (identifier, lemma, entry["start"], entry["end"])
                if key in seen:
                    raise ValueError(f"Duplicate annotation for {key}")
                if not any(
                    (use.lemma, use.start, use.end) == key[1:] for use in self.forms.find(source)
                ):
                    raise ValueError(f"Train evidence does not match a verified form: {key}")
                seen.add(key)
                text = context_text(source, entry["start"], entry["end"])
                self.evidence[lemma].append((key, text, sense))
        for lemma, senses in self.patterns.items():
            checked = {entry[2] for entry in self.evidence[lemma]}
            if set(senses) != checked:
                raise ValueError(f"Each sense of {lemma} needs verified train evidence")

    def equivalent(self, lemma: str, sense: str, translation: str) -> bool:
        return bool(self.patterns[lemma][sense].search(normalize(translation).casefold()))

    def reference_sense(self, lemma: str, translation: str) -> str | None:
        found = [sense for sense in self.patterns[lemma] if self.equivalent(lemma, sense, translation)]
        return found[0] if len(found) == 1 else None


class ContextIndex:
    def __init__(self, lexicon: Lexicon, config: dict, *, include=lambda key: True):
        self.config = config
        self.frequency = {}
        self.index = {}
        for lemma, evidence in lexicon.evidence.items():
            evidence = sorted(entry for entry in evidence if include(entry[0]))
            counts = Counter(sense for _, _, sense in evidence).most_common(2)
            self.frequency[lemma] = (
                counts[0][0] if counts and (len(counts) == 1 or counts[0][1] > counts[1][1]) else None
            )
            usable = [(text, sense) for _, text, sense in evidence if len(text) >= min(config["ngram_range"])]
            if not usable:
                continue
            texts, senses = zip(*usable, strict=True)
            vectorizer = TfidfVectorizer(
                analyzer="char", ngram_range=tuple(config["ngram_range"]), lowercase=False,
                sublinear_tf=True, dtype=np.float32, norm="l2",
            )
            self.index[lemma] = (vectorizer, vectorizer.fit_transform(texts), senses)

    def predict(self, source: str, use: Use) -> str | None:
        if use.lemma not in self.index:
            return None
        vectorizer, fitted, senses = self.index[use.lemma]
        query = vectorizer.transform([context_text(source, use.start, use.end)])
        similarities = (fitted @ query.T).toarray().ravel()
        nearest = sorted(range(len(similarities)), key=lambda index: (-similarities[index], index))
        neighbors = [
            senses[index] for index in nearest[:self.config["neighbors"]]
            if similarities[index] >= self.config["min_similarity"]
        ]
        votes = Counter(neighbors).most_common(2)
        if not votes:
            return None
        sense, count = votes[0]
        tied = len(votes) > 1 and count == votes[1][1]
        if tied or count < self.config["min_votes"] or count / len(neighbors) < self.config["min_share"]:
            return None
        return sense


def usage_dict(identifier: str, use: Use) -> dict:
    return {"id": identifier, **asdict(use)}
