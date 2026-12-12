"""Tests for Arabic Unicode and BM25 normalization utilities."""

from campus_mind.utils.arabic import (
    detect_question_language,
    detect_text_language,
    normalize_for_bm25,
    normalize_unicode_display,
)


def test_normalize_unicode_display_fixes_presentation_forms() -> None:
    # Presentation-form glyphs extracted by standard PDF OCR in اخلاقيات_مهنية.pdf
    broken = "االجتماعية والأخـالقي"
    # Includes Arabic Presentation Form-B ligature U+FEFB (لا) and tatweel
    ligature_sample = "\uFEFB بـد"
    assert normalize_unicode_display(ligature_sample) == "لا بد"
    assert "\u0640" not in normalize_unicode_display(broken)


def test_normalize_for_bm25_canonicalizes_alef_and_diacritics() -> None:
    text = "أَخْلَاقِيَّاتُ الْعَمَلِ وَالْإِدَارَةُ"
    normalized = normalize_for_bm25(text)
    assert normalized == "اخلاقيات العمل والاداره"


def test_language_detection() -> None:
    assert detect_question_language("ما هي أنواع التعلم الآلي؟") == "ar"
    assert detect_question_language("ما الفرق بين Supervised و Unsupervised learning؟") == "ar"
    assert detect_question_language("What are the main components of machine learning?") == "en"
    assert detect_text_language("جدول ساعات العمل Employee 3 MON TUE") == "bilingual"
