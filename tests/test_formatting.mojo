"""Mojo TestSuite for formatting primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.formatting import (
    IsoDate,
    days_in_month,
    format_iso_date,
    format_localized_date,
    pad_number_with_zeros,
    parse_iso_date,
)


def test_pad_number_basic() raises:
    assert_true(pad_number_with_zeros(42, 5) == String("00042"))
    assert_true(pad_number_with_zeros(0, 4) == String("0000"))
    assert_true(pad_number_with_zeros(123, 3) == String("123"))
    assert_true(pad_number_with_zeros(1234, 3) == String("1234"))


def test_parse_iso_date() raises:
    var date = parse_iso_date(String("2026-04-20"))
    assert_true(date.year == 2026)
    assert_true(date.month == 4)
    assert_true(date.day == 20)


def test_format_iso_date_roundtrip() raises:
    var original = IsoDate(2026, 4, 20)
    assert_true(format_iso_date(original) == String("2026-04-20"))
    var reparsed = parse_iso_date(format_iso_date(original))
    assert_true(reparsed.year == original.year)
    assert_true(reparsed.month == original.month)
    assert_true(reparsed.day == original.day)


def test_format_localized_date_english() raises:
    var date = IsoDate(2026, 4, 20)
    assert_true(format_localized_date(date, String("en")) == String("April 20, 2026"))


def test_format_localized_date_east_asian_uses_numeric_months() raises:
    var date = IsoDate(2026, 4, 20)
    assert_true(format_localized_date(date, String("ko")) == String("2026년 4월 20일"))
    assert_true(format_localized_date(date, String("ja")) == String("2026年4月20日"))
    assert_true(format_localized_date(date, String("zh")) == String("2026年4月20日"))


def test_format_localized_date_western_european() raises:
    var date = IsoDate(2026, 4, 20)
    assert_true(
        format_localized_date(date, String("es"))
        == String("20 de abril de 2026")
    )
    assert_true(
        format_localized_date(date, String("fr"))
        == String("20 avril 2026")
    )
    assert_true(
        format_localized_date(date, String("de"))
        == String("20. April 2026")
    )


def test_format_localized_date_russian_uses_genitive() raises:
    var date = IsoDate(2026, 4, 20)
    # апрель → апреля (genitive for dates)
    assert_true(
        format_localized_date(date, String("ru"))
        == String("20 апреля 2026")
    )


def test_format_localized_date_arabic_hindi_swahili() raises:
    var date = IsoDate(2026, 4, 20)
    assert_true(
        format_localized_date(date, String("ar"))
        == String("20 أبريل 2026")
    )
    assert_true(
        format_localized_date(date, String("hi"))
        == String("20 अप्रैल 2026")
    )
    assert_true(
        format_localized_date(date, String("sw"))
        == String("20 Aprili 2026")
    )


def test_days_in_month() raises:
    assert_true(days_in_month(2026, 1) == 31)
    assert_true(days_in_month(2026, 2) == 28)   # non-leap
    assert_true(days_in_month(2024, 2) == 29)   # leap year
    assert_true(days_in_month(2000, 2) == 29)   # divisible by 400
    assert_true(days_in_month(1900, 2) == 28)   # divisible by 100, not 400
    assert_true(days_in_month(2026, 4) == 30)
    assert_true(days_in_month(2026, 12) == 31)


def main() raises:
    var suite = TestSuite()
    suite.test[test_pad_number_basic]()
    suite.test[test_parse_iso_date]()
    suite.test[test_format_iso_date_roundtrip]()
    suite.test[test_format_localized_date_english]()
    suite.test[test_format_localized_date_east_asian_uses_numeric_months]()
    suite.test[test_format_localized_date_western_european]()
    suite.test[test_format_localized_date_russian_uses_genitive]()
    suite.test[test_format_localized_date_arabic_hindi_swahili]()
    suite.test[test_days_in_month]()
    suite^.run()
