"""Retrieval over the sales knowledge base (BM25, no external service needed)."""
import math
import re
from collections import Counter
from pathlib import Path

DOCS_PATH = Path(__file__).parent.parent / "data" / "knowledge.md"
STOP_WORDS = set("a an and are at be by do does for from has have how i in is it of on or our "
                 "the to we what when which who with you your can much long".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Light stemming, so "discounts" matches "discount".
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOP_WORDS]


def load_sections(path: Path = DOCS_PATH) -> list[dict]:
    """Each '## Heading' section of the document is one searchable chunk."""
    parts = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]
    sections = []
    for part in parts:
        title, _, body = part.partition("\n")
        sections.append({"title": title.strip(), "text": body.strip()})
    return sections


class SearchIndex:
    def __init__(self, sections: list[dict], k1: float = 1.5, b: float = 0.75):
        self.sections, self.k1, self.b = sections, k1, b
        # The title counts twice, because it says what the section is about.
        self.counts = [Counter(tokenize(s["title"]) * 2 + tokenize(s["text"])) for s in sections]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / len(self.lengths)
        df = Counter(word for c in self.counts for word in c)
        n = len(sections)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query: str, top: int = 3) -> list[dict]:
        scores = []
        for section, counts, length in zip(self.sections, self.counts, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            score = sum(self.idf[w] * counts[w] * (self.k1 + 1) / (counts[w] + norm)
                        for w in set(tokenize(query)) if w in counts)
            if score > 0:
                scores.append((score, section))
        scores.sort(key=lambda pair: -pair[0])
        return [{**section, "score": round(score, 2)} for score, section in scores[:top]]
