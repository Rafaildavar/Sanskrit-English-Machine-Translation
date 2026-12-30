"""Prompt construction and guards for the two train pilots."""

import random
import re
import unicodedata

from .pilot import COHORTS, SEED, chargrams, digest, twin_pair

# The positive instructions are verbatim from the supplied P2 cell 26 and P3 cell 15.
P0_INSTRUCTIONS = (
    "Translate the following Sanskrit text into English.\n"
    "Produce a faithful and complete translation that preserves the meaning and intent of the original text. "
    "Do not summarize, simplify, omit information, or add content that is not present in the source. "
    "Use natural, grammatically correct English while staying as close as possible to the original meaning. "
    "Preserve proper names and translate technical, philosophical, and culturally specific terms consistently, "
    "using established English equivalents where appropriate. "
    "Retain a Sanskrit term in transliteration only when no reliable English equivalent exists. "
    "If the source is ambiguous, translate it as faithfully as possible without inventing missing information.\n"
    "Do not provide explanations, interpretations, transliteration, notes, alternative translations, or commentary. "
    "Return only the English translation."
)
SYSTEM_PROMPT = """You are translating Sanskrit into English.
Rules:
- Answer in English only. Never answer in Sanskrit, Chinese, Hindi or any other language.
- Do not copy or transliterate the source sentence. Only proper names and untranslatable terms may stay in Latin transliteration.
- Translate the whole sentence, adding nothing.
- No verse numbers, notes, explanations or alternatives."""
STRICT_RETRY = "Translate the complete Sanskrit sentence into English. Output English translation only. Do not repeat, transliterate, explain, summarize, or add notes. If uncertain, provide the closest faithful English translation."
FORBIDDEN_RANGES = [
    (0x4E00, 0x9FFF),
    (0x3400, 0x4DBF),
    (0x20000, 0x2FA1F),
    (0x3040, 0x30FF),
    (0xAC00, 0xD7AF),
    (0x0900, 0x097F),
    (0x0400, 0x052F),
    (0x0600, 0x06FF),
    (0x0E00, 0x0E7F),
]


def render_query(panel, source, examples, *, sanskrit=False, retry=False):
    """Change target instructions only. Keep bilingual examples intact."""
    if len(examples) != 5:
        raise ValueError("This experiment requires five neighbours")
    target = "Sanskrit" if sanskrit else "English"
    if panel == "p2_120":
        if retry:
            raise ValueError("P2 has no retries")
        header = P0_INSTRUCTIONS.replace("English", target)
        demos = "\n\n".join(
            f"Example {rank}\nSanskrit: {sa}\nEnglish: {en}"
            for rank, (sa, en) in enumerate(examples, 1)
        )
        return (
            f"{header}\n\nRelevant parallel examples (retrieved by Sanskrit source similarity):\n"
            f"{demos}\n\nSanskrit source to translate:\n{source}"
        )
    if panel != "p3_60":
        raise ValueError(panel)
    header = SYSTEM_PROMPT
    if retry:
        header += "\n" + STRICT_RETRY
    if sanskrit:
        header = header.replace("English", "Sanskrit").replace(
            "Never answer in Sanskrit,", "Never answer in English,"
        )
    demos = "\n".join(f"Sanskrit: {sa}\nEnglish: {en}" for sa, en in reversed(examples))
    return (
        f"{header}\nThe examples are translations of OTHER passages. "
        f"Use them for terminology and style. Do not copy them.\n{demos}"
        f"\n\nSanskrit: {source}\n{target} translation:"
    )


def wrong_sources(sources, seed=SEED):
    """One seeded derangement per panel, held fixed over all four source weights."""
    ids = sorted(sources)
    rng = random.Random(seed)
    permuted = ids.copy()
    for _ in range(500):
        rng.shuffle(permuted)
        if all(i != j and not twin_pair(sources[i], sources[j]) for i, j in zip(ids, permuted)):
            return dict(zip(ids, permuted, strict=True))
    raise ValueError("Cannot assign distinct non-twin contrast sources")


def build_records(panel, queries, pool, selection):
    """Resolve the same saved examples for every arm without using a query's reference."""
    if panel not in COHORTS or selection["pool_size"] != len(pool):
        raise ValueError("Incorrect panel or retrieval pool size")
    if digest(queries.source_text.tolist()) != selection["source_hash"]:
        raise ValueError("Different query inputs")
    if queries.sentence_id.tolist() != [entry["id"] for entry in selection["queries"]]:
        raise ValueError("Query identity or order changed")
    sources = dict(zip(queries.sentence_id, queries.source_text, strict=True))
    row_ids = set(sources)
    if row_ids.intersection(pool.sentence_id) or not pool.sentence_id.is_unique:
        raise ValueError("Non-disjoint pilot and retrieval pool or duplicate pool IDs")
    donors = wrong_sources(sources)
    needed = {x["id"] for row in selection["queries"] for x in row["neighbors"]}
    indexed = pool[pool.sentence_id.isin(needed)].set_index("sentence_id")
    records = []
    for query, row in zip(queries.itertuples(), selection["queries"], strict=True):
        sid = query.sentence_id
        neighbor_ids = [x["id"] for x in row["neighbors"]]
        sim = [x["cosine"] for x in row["neighbors"]]
        if (
            len(set(neighbor_ids)) != 5
            or len(neighbor_ids) != 5
            or sim != sorted(sim, reverse=True)
        ):
            raise ValueError(f"{sid} needs five distinct ranked IDs")
        if not all(-1.0001 <= x <= 1.0001 for x in sim):
            raise ValueError("Invalid cosine similarity")
        matches = indexed.loc[neighbor_ids]
        examples = list(zip(matches.source_text, matches.target_text, strict=True))
        twins = [twin_pair(query.source_text, src) for src, _ in examples]
        if twins != [x["twin"] for x in row["neighbors"]]:
            raise ValueError("Inconsistent source-twin audit")
        if panel == "p2_120" and (
            matches.document_group_id.eq(query.document_group_id).any() or any(twins)
        ):
            raise ValueError("P2 must be cross-work and twin-free")
        if panel == "p3_60" and matches.document_id.str.contains("GK19rag", case=False).any():
            raise ValueError("P3 excludes Raghuvamsha from retrieval")
        records.append(
            {
                "id": sid,
                "document": query.document_id,
                "genre": query.genre,
                "panel": panel,
                "source": query.source_text,
                "wrong_id": donors[sid],
                "wrong_source": sources[donors[sid]],
                "neighbor_ids": neighbor_ids,
                "examples": examples,
                "has_twin": any(twins),
            }
        )
    return records


def paired_prompts(record, retry=False):
    args = (record["panel"], record["source"], record["examples"])
    return {
        "greedy": render_query(*args, retry=retry),
        "language": render_query(*args, sanskrit=True, retry=retry),
        "source": render_query(args[0], record["wrong_source"], args[2], retry=retry),
    }


def forbidden(text):
    return any(lo <= ord(ch) <= hi for ch in text for lo, hi in FORBIDDEN_RANGES)


def folded(text):
    return "".join(ch for ch in unicodedata.normalize("NFKD", text.lower()) if ch.isalpha())


def output_flags(source, text, detect_language=None):
    """Use P3's pre-retry flags. Track short exact copies and unscorable LID separately."""
    text = text.strip()
    a, b = folded(source), folded(text)
    aa, bb = chargrams(a), chargrams(b)
    share = len(aa & bb) / max(len(bb), 1)
    copy = len(a) >= 25 and len(b) >= 25 and share > 0.65
    script = forbidden(text)
    lang = "short"
    if len(text.split()) >= 3:
        if detect_language is None:
            from langdetect import DetectorFactory, LangDetectException, detect

            DetectorFactory.seed = SEED
            try:
                lang = detect(text)
            except LangDetectException:
                lang = "unknown"
        else:
            lang = detect_language(text)
    non_en = script or lang not in {"en", "short", "unknown"}
    return {
        "empty": not text,
        "forbidden": script,
        "language": lang,
        "non_english": non_en,
        "mixed": bool(script and re.search("[A-Za-z]", text)),
        "copy": copy,
        "exact": bool(a and a == b),
        "copy_share": share,
        "copy_or_non_english": copy or non_en,
        "bad": copy or non_en or not text,
    }
