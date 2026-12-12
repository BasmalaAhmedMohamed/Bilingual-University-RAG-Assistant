"""Arabic & bilingual text normalization utilities."""

import re
import unicodedata
from typing import Literal

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL_RE = re.compile(r"\u0640+")
_WHITESPACE_RE = re.compile(r"[ \t]+")

# Map Arabic Presentation Forms and non-standard ligatures cleanly via NFKC,
# plus canonicalize alef/alef-maqsura/teh-marbuta for BM25 lexical matching.
_BM25_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
        "ة": "ه",
    }
)


def normalize_unicode_display(text: str) -> str:
    """Normalize Arabic Presentation Forms (e.g., broken lam-alef ligatures) for clean display."""
    if not text:
        return ""
    # NFKC converts Arabic Presentation Forms-A/B (U+FB50..U+FEFF) into canonical Arabic letters.
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _TATWEEL_RE.sub("", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()


def normalize_for_bm25(text: str) -> str:
    """Normalize Arabic and English text for lexical BM25 indexing and querying."""
    normalized = normalize_unicode_display(text)
    normalized = _ARABIC_DIACRITICS_RE.sub("", normalized)
    normalized = normalized.translate(_BM25_CHAR_MAP)
    return normalized.lower()


def detect_text_language(text: str) -> Literal["ar", "en", "bilingual"]:
    """Detect whether text is Arabic, English, or mixed bilingual."""
    ar_count = len(_ARABIC_CHAR_RE.findall(text))
    en_count = len(_LATIN_CHAR_RE.findall(text))
    if ar_count == 0 and en_count == 0:
        return "en"
    if ar_count > 0 and en_count > 0:
        total = ar_count + en_count
        if min(ar_count, en_count) / total >= 0.2:
            return "bilingual"
    return "ar" if ar_count >= en_count else "en"


def detect_question_language(text: str) -> Literal["ar", "en"]:
    """Detect primary query language ('ar' or 'en') for answering."""
    ar_count = len(_ARABIC_CHAR_RE.findall(text))
    en_count = len(_LATIN_CHAR_RE.findall(text))
    # Even if an Arabic query includes English technical terms, Arabic script signals an Arabic user.
    if ar_count >= 2 or ar_count > en_count:
        return "ar"
    return "en"
