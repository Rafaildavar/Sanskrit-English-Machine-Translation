import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from tracking import tracked_run
import mlflow

from ..config import fingerprint, write_json
from ..corpus import normalize, prepare_corpus
from .forms import Forms, equivalent_pattern

# These forms and English cues are hypotheses. A cue in a parallel segment
# does not establish a sense alignment and cannot create verified evidence.
SEEDS = {
    "dharma": (
        "dharma dharmaḥ dharmo dharmam dharme dharmasya dharmeṇa dharmāḥ dharmān dharmāṇām",
        {"teaching": ["teaching", "teachings", "doctrine"], "duty": ["duty", "duties", "righteousness"],
         "phenomenon": ["phenomenon", "phenomena", "element", "elements"]},
    ),
    "artha": (
        "artha arthaḥ artho artham arthe arthasya arthena arthāḥ arthān arthānām",
        {"purpose": ["purpose", "aim", "goal"], "meaning": ["meaning", "sense", "significance"],
         "wealth": ["wealth", "money", "property"], "object": ["object", "objects"]},
    ),
    "guṇa": (
        "guṇa guṇaḥ guṇo guṇam guṇe guṇasya guṇena guṇāḥ guṇān guṇānām",
        {"quality": ["quality", "qualities", "property"], "virtue": ["virtue", "virtues", "merit"],
         "strand": ["strand", "strands", "cord", "rope"], "constituent": ["constituent", "constituents", "mode"]},
    ),
    "karman": (
        "karma karmāṇi karmaṇaḥ karmāṇām karmaṇā karmaṇi karmabhiḥ",
        {"action": ["action", "actions", "act", "deed", "deeds"], "rite": ["ritual", "rite", "rites", "ceremony"],
         "activity": ["work", "task"]},
    ),
    "yoga": (
        "yoga yogaḥ yogo yogam yoge yogasya yogena yogāḥ yogān",
        {"practice": ["practice", "meditation", "discipline"], "union": ["union", "conjunction", "combination"],
         "method": ["method", "means", "technique"]},
    ),
    "manas": (
        "manas manaḥ mano manasaḥ manasā manasi manāṃsi",
        {"mind": ["mind", "minds", "mental faculty"], "intention": ["intention", "resolve", "thought"]},
    ),
    "buddhi": (
        "buddhi buddhiḥ buddhiṃ buddhim buddheḥ buddhyā buddhau buddhayaḥ",
        {"intellect": ["intellect", "intelligence", "discernment"],
         "understanding": ["understanding", "knowledge", "awareness"], "decision": ["decision", "determination", "resolve"]},
    ),
    "ātman": (
        "ātman ātmā ātmānam ātmanaḥ ātmanā ātmani ātmanām",
        {"self": ["self", "soul", "spirit"], "reflexive": ["himself", "herself", "itself", "oneself"],
         "nature": ["nature", "essence"]},
    ),
    "kāma": (
        "kāma kāmaḥ kāmo kāmam kāme kāmasya kāmena kāmāḥ kāmān",
        {"desire": ["desire", "desires", "wish", "wishes"], "love": ["love", "passion"], "pleasure": ["pleasure", "enjoyment"]},
    ),
    "śūnya": (
        "śūnya śūnyaḥ śūnyo śūnyam śūnye śūnyasya śūnyena śūnyā",
        {"empty": ["empty", "vacant", "devoid"], "zero": ["zero", "nothing"], "emptiness": ["void", "emptiness"]},
    ),
    "rasa": (
        "rasa rasaḥ raso rasam rase rasasya rasena rasāḥ rasān",
        {"taste": ["taste", "flavor", "flavour"], "liquid": ["juice", "sap", "fluid"],
         "aesthetic": ["sentiment", "aesthetic experience", "aesthetic flavor"], "essence": ["essence", "extract"]},
    ),
    "bhāva": (
        "bhāva bhāvaḥ bhāvo bhāvam bhāve bhāvasya bhāvena bhāvāḥ bhāvān",
        {"state": ["state", "condition"], "existence": ["existence", "being"],
         "feeling": ["feeling", "emotion", "sentiment"], "intention": ["intention", "disposition"]},
    ),
    "kāla": (
        "kāla kālaḥ kālo kālam kāle kālasya kālena kālāḥ kālān",
        {"time": ["time", "period", "season"], "death": ["death", "fate"], "color": ["black", "dark"]},
    ),
    "doṣa": (
        "doṣa doṣaḥ doṣo doṣam doṣe doṣasya doṣeṇa doṣāḥ doṣān",
        {"fault": ["fault", "faults", "defect", "blemish"], "humor": ["humor", "humour", "humors", "humours"],
         "vice": ["vice", "vice of", "sin", "sins"]},
    ),
    "ākāśa": (
        "ākāśa ākāśaḥ ākāśo ākāśam ākāśe ākāśasya ākāśena",
        {"space": ["space", "expanse"], "sky": ["sky", "air"], "ether": ["ether", "aether"]},
    ),
}


def propose_terms(config: dict, work: Path, limit: int) -> None:
    corpus, _ = prepare_corpus(config, work)
    specs = {lemma: {"forms": wordlist.split(), "senses": senses} for lemma, (wordlist, senses) in SEEDS.items()}
    identity = {
        "prepared_fingerprint": corpus.manifest["fingerprint"], "limit": limit,
        "seeds_sha256": fingerprint(specs), "min_occurrences": 25, "examples_per_bucket": 6,
    }
    directory = work / "terminology" / f"proposals-{fingerprint(identity)[:16]}"
    if (directory / "proposals.json").exists():
        print(f"Reused {directory}")
        return
    index = Forms(specs)
    patterns = {
        lemma: {name: equivalent_pattern(phrases) for name, phrases in spec["senses"].items()}
        for lemma, spec in specs.items()
    }
    totals = Counter()
    segments = Counter()
    form_counts = defaultdict(Counter)
    cue_counts = defaultdict(Counter)
    examples = defaultdict(list)
    read = 0
    with tracked_run(
        "Предложения многозначных лемм из train",
        stage="terminology-proposals", config=identity,
        rationale=(
            "Ограничиваем поиск разрешёнными train-парами. Совпадение английской подсказки "
            "служит способом собрать примеры для эксперта. Значения и соответствия остаются непроверенными."
        ),
    ) as note:
        for row in corpus.rows("train", eligible=True):
            read += 1
            source = normalize(row["sanskrit"])
            target = normalize(row["english"])
            target_lower = target.casefold()
            found = set()
            for use in index.find(source):
                found.add(use.lemma)
                totals[use.lemma] += 1
                form_counts[use.lemma][use.form] += 1
                hits = [sense for sense, pattern in patterns[use.lemma].items() if pattern.search(target_lower)]
                cue_counts[use.lemma].update(hits)
                if len(hits) == 1:
                    bucket = hits[0]
                else:
                    bucket = "multiple_cues" if hits else "no_cue"
                sample = examples[use.lemma, bucket]
                if len(sample) < identity["examples_per_bucket"]:
                    sample.append({
                        "id": corpus.id(row), **asdict(use), "sanskrit": source, "english": target,
                        "automatic_sense_cues": hits, "status": "unverified",
                        "reviewed_sense": None, "reviewer_comment": None,
                    })
            segments.update(found)

        selected = [
            lemma for lemma, _ in totals.most_common()
            if totals[lemma] >= identity["min_occurrences"] and len(cue_counts[lemma]) >= 2
        ][:limit]
        review_rows = [
            row for (lemma, _), rows in examples.items() if lemma in selected for row in rows
        ]
        directory.mkdir(parents=True, exist_ok=True)
        report = {
            **identity, "run_id": note.stem, "eligible_train_segments_scanned": read,
            "status": "unverified", "review_examples": len(review_rows),
            "candidates": {
                lemma: {
                    **specs[lemma], "occurrences": totals[lemma], "segments": segments[lemma],
                    "segment_coverage": segments[lemma] / read,
                    "attested_forms": dict(form_counts[lemma]), "english_cue_counts": dict(cue_counts[lemma]),
                }
                for lemma in selected
            },
        }
        review = directory / "review_candidates.jsonl"
        with review.open("w", encoding="utf-8") as file:
            for row in review_rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(directory / "proposals.json", report)
        mlflow.log_artifacts(str(directory))
        mlflow.log_metrics({
            "train_segments_scanned": read, "candidate_lemmas": len(selected), "review_examples": len(review_rows),
        })
        with note.open("a", encoding="utf-8") as file:
            file.write(
                f"\n## Результат\n\nПросмотрено {read:,} разрешённых train-пар. "
                f"Отобрано {len(selected)} лемм и {len(review_rows)} примеров для ручной проверки.\n"
            )
    print(directory)
    print(json.dumps({"run_id": note.stem, "selected": selected, "review_examples": len(review_rows)}, ensure_ascii=False))
