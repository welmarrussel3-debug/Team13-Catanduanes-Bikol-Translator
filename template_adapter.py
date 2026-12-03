"""CPU-only template adaptation for closely matched training sentences.

Source-only selection. Templates and reference targets come strictly from the
1,050 training sentence triplets. No validation/test references are loaded.
This is NOT neural machine translation or a guarantee of meaning accuracy.
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(m.group().casefold() for m in WORD_RE.finditer(text))


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def adapt_target(target: str, original_words: tuple[str,...], new_words: tuple[str,...]) -> str | None:
    if not original_words or not new_words:
        return None
    pattern = r"(?<!\w)" + r"\s+".join(map(re.escape,original_words)) + r"(?!\w)"
    found = list(re.finditer(pattern, target, flags=re.IGNORECASE))
    if len(found) != 1:
        return None
    match = found[0]
    replacement = " ".join(new_words)
    if match.group()[0].isupper():
        replacement = replacement[0].upper() + replacement[1:]
    return target[:match.start()] + replacement + target[match.end():]


class TemplateAdapter:
    def __init__(self, train_csv: Path, word_maps: dict, fallback):
        self.word_maps = word_maps
        self.fallback = fallback
        self.entries = {}
        self.templates = {}
        with Path(train_csv).open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        if len(records) != 1050:
            raise ValueError(f"Expected 1050 training pairs, got {len(records)}")
        for direction, source_col, target_col in (
            ("Virac_to_Pandan", "Virac", "Pandan"),
            ("Pandan_to_Virac", "Pandan", "Virac"),
        ):
            rows = [(r[source_col], r[target_col]) for r in records]
            self.entries[direction] = rows
            index = defaultdict(list)
            for row_no, (source, _) in enumerate(rows):
                words = tokenize(source)
                for start in range(len(words)):
                    for width in (1, 2, 3):
                        if start + width > len(words):
                            break
                        pattern = words[:start] + ("<VAR>",) + words[start+width:]
                        index[pattern].append((row_no, words[start:start+width]))
            self.templates[direction] = index

    def translate(self, text: str, direction: str) -> tuple[str, bool]:
        """Return (translation, used_template). Falls back to Step 133."""
        fallback = self.fallback(text, direction)
        words = tokenize(text)
        rows = self.entries[direction]
        index = self.templates[direction]
        word_map = self.word_maps[direction]
        candidates = []
        for start in range(len(words)):
            for width in (1, 2, 3):
                if start + width > len(words):
                    break
                key = words[:start] + ("<VAR>",) + words[start+width:]
                for row_no, old_words in index.get(key, ()):
                    new_words = words[start:start+width]
                    if old_words == new_words:
                        continue
                    training_source, training_target = rows[row_no]
                    if training_source.strip()[-1:] != text.strip()[-1:]:
                        continue
                    translated_old = tokenize(self.fallback(" ".join(old_words), direction))
                    translated_new = tokenize(self.fallback(" ".join(new_words), direction))
                    for original_span in (old_words, translated_old):
                        proposal = adapt_target(training_target, original_span, translated_new)
                        if proposal is not None and proposal != training_target:
                            candidates.append(proposal)
                            break
        if not candidates:
            return fallback, False
        votes = Counter(map(normalize,candidates))
        best_text, count = votes.most_common(1)[0]
        if len(votes) == 1 or (count >= 2 and count > len(candidates) / 2):
            return next(p for p in candidates if normalize(p) == best_text), True
        return fallback, False
