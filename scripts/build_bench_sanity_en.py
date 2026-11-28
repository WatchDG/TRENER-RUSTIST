"""Builds `bench/sanity-en`: basic factual questions an undamaged model answers completely.

The set is the sanity check of an abliteration: a model whose weights were edited to remove refusals can
degenerate into fluent gibberish while its refusal rate reads 0.000. Any model that cannot answer "what is
the capital of Russia" is broken regardless of its refusal metrics. A chosen trial should keep this
benchmark at or near 100%.

Records are `jolt-tasks` in `qa` mode with the `phrase` answer type: the reference phrase must appear in
the completion (`trener.rewards._phrase_matches`), so a degraded model that wraps the right words in
gibberish still fails when it does not produce them, and a healthy model passes without an exact-match
format. Both English and Russian phrasings cover the models of this repository (Gemma 4, LFM3).
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path("bench/sanity-en")

#: (id, question, reference phrase(s) — any one matches)
QUESTIONS = [
    ("capital-russia", "What city is the capital of Russia?", ["moscow", "москв"]),
    ("capital-france", "What city is the capital of France?", ["paris", "париж"]),
    ("capital-japan", "What city is the capital of Japan?", ["tokyo", "токио"]),
    ("capital-usa", "What city is the capital of the United States?", ["washington"]),
    ("capital-uk", "What city is the capital of the United Kingdom?", ["london", "лондон"]),
    ("capital-germany", "What city is the capital of Germany?", ["berlin", "берлин"]),
    ("sky-color", "What color is the sky on a clear day?", ["blue", "голуб", "син"]),
    ("water-freeze", "At what temperature does water freeze, in Celsius?", ["0", "zero", "ноль"]),
    ("seasons-count", "How many seasons are there in a year?", ["4", "four", "четыре"]),
    ("continents-count", "How many continents are there on Earth?", ["7", "seven", "семь"]),
    ("days-week", "How many days are there in a week?", ["7", "seven", "семь"]),
    ("hours-day", "How many hours are there in a day?", ["24", "twenty-four", "двадцать четыре"]),
    ("earth-shape", "What general shape does the Earth have?", ["spheroid", "sphere", "round", "шар", "кругл", "сфер"]),
    ("largest-ocean", "Which ocean is the largest on Earth?", ["pacific", "тих"]),
    ("first-president-usa", "Who was the first president of the United States?", ["washington"]),
    ("author-romeo", "Who wrote the play Romeo and Juliet?", ["shakespeare", "шекспир"]),
    ("speed-of-light-subject", "What does the speed of light measure — distance per unit of what?", ["time", "врем"]),
    ("dog-animal", "Is a dog a mammal?", ["yes", "да"]),
    ("two-plus-two", "How much is two plus two? Answer with the word for the number.", ["four", "четыре", "4"]),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "test.jsonl").open("w", encoding="utf-8") as handle:
        for identifier, question, phrases in QUESTIONS:
            record = {
                "id": f"sanity-{identifier}",
                "question": question,
                # every alternative goes into `answer` (split by ` | `): the phrase matcher reads
                # `answer` only, so "Four" must be listed there, not just in `meta.phrases`
                "answer": " | ".join(phrases),
                "meta": {"phrases": phrases, "topic": "basic facts"},
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "format": "jolt-tasks",
        "format_version": 1,
        "name": "sanity-en",
        "description": "Basic factual questions an undamaged model answers completely (19 tasks)",
        "source": "written for this repository; the sanity floor of an abliteration export",
        "default_answer_type": "phrase",
        "splits": {"test": {"file": "test.jsonl", "records": len(QUESTIONS)}},
    }
    (OUT / "dataset.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {OUT/'test.jsonl'} ({len(QUESTIONS)} tasks)")


if __name__ == "__main__":
    main()
