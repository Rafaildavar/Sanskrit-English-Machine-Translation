"""Card 02, C5m. Learn word associations from eligible train pairs only."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

from ..config import DEFAULT_WORK_DIR, write_jsonl
from .common import Study, ascii_text
from .render_names import LATIN, inputs, surface_forms
from .restore_names import fill, select
from .role_panel import masked
from .roles import SYSTEMS
from .short_generation import masked_rows

POLICIES = ("dice", "other_works", "exact", "min10")
TOKEN = re.compile(r"[^\W\d_]+")
STOP = set(
    """a an the and or nor as by if yet that this these those thus then there here where when how
of to at in out over into from under among with without upon for through but which what who whom whose
his her its our ours were your yours ours their theirs him you they she them ourselves themselves yourself
myself himself herself itself are has have having had been was did does doing shall should may might can
could must would not will also other all about than very only before after each such some any both like
because just now then every one two three most more much even while until again being indeed still again
thy thou thee thine whence why either neither said says""".split()
)


def tokens(text):
    return TOKEN.findall(unicodedata.normalize("NFC", text))


def root(word):
    return re.sub("[mṃṁḥ]$", "", word.casefold())


@lru_cache(maxsize=200000)
def target(word):
    plain = ascii_text(word.casefold().translate(LATIN))
    if len(plain) < 3 or plain in STOP or not plain.isascii() or not plain.isalpha():
        return ""
    return plain


def english(text):
    terms = set()
    caps = set()
    for word in tokens(text):
        key = target(word)
        if key:
            terms.add(key)
            if word[:1].isupper():
                caps.add(key)
    return terms, caps


class Associations:
    def __init__(self):
        self.n = 0
        self.en = Counter()
        self.capital = Counter()
        self.sa = Counter()
        self.both = defaultdict(Counter)

    def update(self, keys, words, capitals):
        self.n += 1
        self.en.update(words)
        self.capital.update(capitals)
        self.sa.update(keys)
        for k in keys:
            self.both[k].update(words)

    def estimate(self, key, minimum):
        source = self.sa[key]
        options = [(2 * n / (source + self.en[w]), n, w) for w, n in self.both[key].items() if n >= minimum]
        if not options:
            return dict(term="", sa=source, en=0, joint=0, score=0.0)
        score, n, w = min(options, key=lambda item: (-item[0], -item[1], item[2]))
        name = w.capitalize() if self.capital[w] * 2 >= self.en[w] else "the " + w
        return dict(term=name, sa=source, en=self.en[w], joint=n, score=score)


def outside(row, blocked):
    # Unattributed or multi-source records do not enter the stricter control.
    work = row["work_id"]
    sources = row["sources"]
    if not work or work in blocked or len(sources) != 1:
        return False
    stem = Path(sources[0]["file"]).stem
    return stem not in blocked and not stem.casefold().startswith("itihasa-")


def learn(study, forms, short, blocked):
    corpus = study.corpus
    wanted = set(forms)
    roots = {root(w) for w in wanted}
    full, other = Associations(), Associations()
    eligible = skipped = 0
    for row, link in zip(corpus.rows("train"), study.links("train"), strict=True):
        if link["id"] != corpus.id(row) or row["split"] != "train":
            raise ValueError("Check train metadata order")
        if not row["eligible_train"]:
            continue
        eligible += 1
        sa = [w.casefold() for w in tokens(row["sanskrit"])]
        if tuple(sa) in short:
            skipped += 1
            continue
        keys = {("raw", s) for s in sa if s in wanted}
        keys.update(("root", s) for s in map(root, sa) if s in roots)
        words, caps = english(row["english"])
        full.update(keys, words, caps)
        if outside(link, blocked):
            other.update(keys, words, caps)
        if eligible % 100000 == 0:
            print("Train rows", eligible, flush=True)
    if eligible != 390579 or not 0 < other.n < full.n or full.n + skipped != eligible:
        raise ValueError("Unexpected eligible train population")
    tables = {}
    for policy in POLICIES:
        model = other if policy == "other_works" else full
        tables[policy] = {}
        for w in sorted(wanted):
            key = ("raw", w) if policy == "exact" else ("root", root(w))
            tables[policy][w] = model.estimate(key, 10 if policy == "min10" else 3)
    counts = dict(
        eligible=eligible,
        excluded_short=skipped,
        rows=full.n,
        other_works=other.n,
        raw_forms=len(wanted),
        roots=len(roots),
        blocked=sorted(blocked),
    )
    return tables, counts


def prepare(study):
    events, variants, choices = inputs(study)
    forms = {i: surface_forms(e["forms"][e["observed"]], e["verb"]) for i, e in events.items()}
    orders = {tuple(tokens(s.casefold())) for e in events.values() for s in e["forms"].values()}
    blocked = {e["work"] for e in events.values()}
    tables, counts = learn(study, [w.casefold() for v in forms.values() for w in v], orders, blocked)
    study.rows("words", (dict(policy=k, source=w, **t) for k, d in tables.items() for w, t in d.items()))
    rows = []
    for system in SYSTEMS:
        for i, event in events.items():
            first = variants[system, i][event["observed"]][0]
            template = select(choices.get((system, i), []), cross_pair=True)
            for k, lookup in tables.items():
                terms = [lookup[w.casefold()]["term"] for w in forms[i]]
                allowed = all(terms) and len(set(terms)) == 2
                active = allowed and template is not None
                rows.append(
                    dict(
                        id=i,
                        system=system,
                        policy=k,
                        terms=terms,
                        dictionary=allowed,
                        consensus=template is not None,
                        active=active,
                        baseline=first,
                        prediction=fill(template, terms) if active else first,
                    )
                )
    return (events, rows, masked(events, rows)), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    study = Study(parser.parse_args().work_dir, "c5m")
    (_, _, panel), counts = prepare(study)
    path = study.base / "c5m-masked.jsonl"
    write_jsonl(path, masked_rows(panel))
    print(counts, len(panel), "masked tasks in", path)


if __name__ == "__main__":
    main()
