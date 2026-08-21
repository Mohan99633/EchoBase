"""EchoBase Robust Text Cleaning, Deduplication, and Quality Scoring Engine."""

import hashlib
import html
import logging
import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# Script Unicode Ranges for Indic and Latin Languages
SCRIPT_RANGES = {
    "as": (0x0980, 0x09FF),  # Bengali-Assamese
    "bn": (0x0980, 0x09FF),  # Bengali
    "gu": (0x0A80, 0x0AFF),  # Gujarati
    "hi": (0x0900, 0x097F),  # Devanagari
    "kn": (0x0C80, 0x0CFF),  # Kannada
    "ml": (0x0D00, 0x0D7F),  # Malayalam
    "mr": (0x0900, 0x097F),  # Devanagari
    "ne": (0x0900, 0x097F),  # Devanagari
    "or": (0x0B00, 0x0B7F),  # Odia
    "pa": (0x0A00, 0x0A7F),  # Gurmukhi
    "sa": (0x0900, 0x097F),  # Devanagari
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
    "ur": (0x0600, 0x06FF),  # Arabic / Urdu
    "en": (0x0020, 0x007F),  # Basic Latin
}

# Common Web Boilerplate & Cookie Patterns to Strip
BOILERPLATE_PATTERNS = [
    re.compile(r"cookie policy|privacy policy|terms of service|all rights reserved", re.IGNORECASE),
    re.compile(r"click here to (subscribe|read more|continue)", re.IGNORECASE),
    re.compile(r"follow us on (facebook|twitter|instagram|youtube|linkedin)", re.IGNORECASE),
    re.compile(r"javascript is disabled|enable javascript", re.IGNORECASE),
    re.compile(r"advertisement|sponsored content", re.IGNORECASE),
]

HTML_TAG_REGEX = re.compile(r"<[^>]+>")
WHITESPACE_REGEX = re.compile(r"[\r\t\f\v ]+")
NEWLINE_REGEX = re.compile(r"\n\s*\n+")


class TextCleaner:
    """Cleans, normalizes, and scores text quality across Indic and multilingual corpora."""

    @staticmethod
    def clean_text(raw_text: str) -> str:
        """Thoroughly clean text while preserving Indic scripts, punctuation, and structural flow."""
        if not raw_text:
            return ""

        # 1. Unescape HTML entities & strip HTML tags
        text = html.unescape(raw_text)
        text = HTML_TAG_REGEX.sub(" ", text)

        # 2. Unicode NFC Normalization
        text = unicodedata.normalize("NFC", text)

        # 3. Filter null bytes and non-printable control characters (preserve \n)
        cleaned_chars = []
        for ch in text:
            code = ord(ch)
            if ch == "\n" or (code >= 32 and code != 127 and not (0xD800 <= code <= 0xDFFF)):
                cleaned_chars.append(ch)
        text = "".join(cleaned_chars)

        # 4. Remove common web boilerplate lines
        lines = [line.strip() for line in text.split("\n")]
        filtered_lines = []
        for line in lines:
            if not line:
                continue
            # Drop very short lines matching boilerplate
            if len(line) < 120 and any(p.search(line) for p in BOILERPLATE_PATTERNS):
                continue
            filtered_lines.append(line)

        text = "\n".join(filtered_lines)

        # 5. Normalize whitespace
        text = WHITESPACE_REGEX.sub(" ", text)
        text = NEWLINE_REGEX.sub("\n\n", text)
        return text.strip()

    @staticmethod
    def compute_quality_score(text: str, language: str = "en") -> float:
        """Compute composite quality score (0.0 to 1.0) based on length, script fidelity, and structure."""
        if not text or len(text.strip()) < 20:
            return 0.1

        score = 1.0
        char_len = len(text)

        # 1. Length scoring (ideal passage: 150 - 2500 chars)
        if char_len < 60:
            score -= 0.35
        elif char_len < 120:
            score -= 0.15
        elif char_len > 4000:
            score -= 0.10

        # 2. Script fidelity check for Indic languages
        if language in SCRIPT_RANGES and language != "en":
            min_r, max_r = SCRIPT_RANGES[language]
            indic_chars = sum(1 for ch in text if min_r <= ord(ch) <= max_r)
            total_alpha = sum(1 for ch in text if ch.isalpha())
            if total_alpha > 0:
                script_ratio = indic_chars / total_alpha
                if script_ratio < 0.40:
                    score -= 0.30
                elif script_ratio < 0.60:
                    score -= 0.15

        # 3. Repeated character / spam penalty
        max_repeated = 0
        cur_repeated = 1
        for i in range(1, len(text)):
            if text[i] == text[i - 1]:
                cur_repeated += 1
                max_repeated = max(max_repeated, cur_repeated)
            else:
                cur_repeated = 1
        if max_repeated >= 6:
            score -= 0.30

        # 4. Excessive punctuation ratio penalty
        punct_count = sum(1 for ch in text if unicodedata.category(ch).startswith("P"))
        if char_len > 0 and (punct_count / char_len) > 0.35:
            score -= 0.25

        return round(max(0.05, min(1.0, score)), 3)


class SimHasher:
    """64-bit SimHash implementation for near-duplicate text detection."""

    @staticmethod
    def _tokenize_shingles(text: str, k: int = 3) -> List[str]:
        words = re.findall(r"[\w\u0900-\u0DFF]+", text.lower())
        if len(words) < k:
            return words
        return [" ".join(words[i:i + k]) for i in range(len(words) - k + 1)]

    @classmethod
    def compute_simhash(cls, text: str) -> int:
        shingles = cls._tokenize_shingles(text)
        if not shingles:
            return 0

        v = [0] * 64
        for shingle in shingles:
            h = int(hashlib.md5(shingle.encode("utf-8")).hexdigest()[:16], 16)
            for i in range(64):
                bit = (h >> i) & 1
                v[i] += 1 if bit else -1

        fingerprint = 0
        for i in range(64):
            if v[i] > 0:
                fingerprint |= (1 << i)
        return fingerprint

    @staticmethod
    def hamming_distance(h1: int, h2: int) -> int:
        x = (h1 ^ h2) & 0xFFFFFFFFFFFFFFFF
        return bin(x).count("1")


class Deduplicator:
    """Deduplication manager tracking exact and near-duplicates per language."""

    def __init__(self, simhash_threshold: int = 3):
        self.simhash_threshold = simhash_threshold
        self.exact_hashes: Set[str] = set()
        self.simhashes: List[int] = []
        self.stats = {
            "input_records": 0,
            "exact_duplicates": 0,
            "near_duplicates": 0,
            "retained_records": 0,
            "per_language": {},
        }

    @staticmethod
    def compute_exact_hash(text: str) -> str:
        normalized = unicodedata.normalize("NFC", text.strip().lower())
        normalized = re.sub(r"\s+", " ", normalized)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def is_duplicate(self, text: str, language: str = "en") -> Tuple[bool, str]:
        """Check if text is an exact or near duplicate."""
        if language not in self.stats["per_language"]:
            self.stats["per_language"][language] = {
                "input": 0,
                "exact_duplicates": 0,
                "near_duplicates": 0,
                "retained": 0,
            }

        lang_stat = self.stats["per_language"][language]
        self.stats["input_records"] += 1
        lang_stat["input"] += 1

        # 1. Exact Duplicate Check
        exact_h = self.compute_exact_hash(text)
        if exact_h in self.exact_hashes:
            self.stats["exact_duplicates"] += 1
            lang_stat["exact_duplicates"] += 1
            return True, "exact_duplicate"

        # 2. Near-Duplicate Check via SimHash (for sufficiently long texts)
        if len(text) > 80:
            sh = SimHasher.compute_simhash(text)
            for existing_sh in self.simhashes[-3000:]:  # Windowed check for high performance
                if SimHasher.hamming_distance(sh, existing_sh) <= self.simhash_threshold:
                    self.stats["near_duplicates"] += 1
                    lang_stat["near_duplicates"] += 1
                    return True, "near_duplicate"

            self.simhashes.append(sh)

        self.exact_hashes.add(exact_h)
        self.stats["retained_records"] += 1
        lang_stat["retained"] += 1
        return False, "unique"

    def get_report(self) -> Dict[str, Any]:
        total_in = max(1, self.stats["input_records"])
        total_removed = self.stats["exact_duplicates"] + self.stats["near_duplicates"]
        dup_pct = round((total_removed / total_in) * 100.0, 2)

        report = {
            "input_records": self.stats["input_records"],
            "exact_duplicates": self.stats["exact_duplicates"],
            "near_duplicates": self.stats["near_duplicates"],
            "removed_records": total_removed,
            "retained_records": self.stats["retained_records"],
            "duplicate_percentage": dup_pct,
            "per_language_statistics": {},
        }

        for lang, s in self.stats["per_language"].items():
            l_in = max(1, s["input"])
            l_rem = s["exact_duplicates"] + s["near_duplicates"]
            report["per_language_statistics"][lang] = {
                "input": s["input"],
                "exact_duplicates": s["exact_duplicates"],
                "near_duplicates": s["near_duplicates"],
                "retained": s["retained"],
                "duplicate_percentage": round((l_rem / l_in) * 100.0, 2),
            }

        return report
