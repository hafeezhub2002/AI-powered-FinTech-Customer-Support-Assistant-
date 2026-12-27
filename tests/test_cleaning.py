"""Unit tests for text cleaning, rupee symbol fixing, broken values, and dedup."""

from backend.app.services.preprocessing import (
    clean_text,
    find_unclear_currency_values,
    _normalize_template,
)


def test_square_box_replaced_only_before_digits():
    raw = "Minimum ■1,000 and max ■50,00,000. Bullet ■ stays."
    cleaned = clean_text(raw)
    assert "₹1,000" in cleaned
    assert "₹50,00,000" in cleaned
    assert "Bullet ■ stays." in cleaned


def test_markdown_bold_asterisks_stripped():
    assert clean_text("Penalty of **1.00%** applies.") == "Penalty of 1.00% applies."


def test_broken_indian_currency_flagged_without_guessing():
    assert find_unclear_currency_values("Fee is ₹1,00,0 + GST") == ["₹1,00,0"]
    assert find_unclear_currency_values("Daily limit: ₹5,00,0 | Cap: ₹25,000") == ["₹5,00,0"]
    assert find_unclear_currency_values("Normal ₹1,00,000 and ₹50,00,000 and ₹999") == []


def test_template_normalizer_collapses_section_numbers_and_split_tables():
    a = "Standard FB-SAV-OPS-004 applies. Rule 4.1: limits. [[TABLE_1]]"
    b = "Standard FB-SAV-OPS-005 applies. Rule 5.1: limits. [[TABLE_2]] [[TABLE_3]]"
    assert _normalize_template(a) == _normalize_template(b)
