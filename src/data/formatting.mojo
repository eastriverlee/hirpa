"""Format conversion primitives — zero padding, localized dates.

Pure deterministic string manipulation. The numeric computation is
language-agnostic; only the prose framing (month names, separator
conventions) varies by language.

Scope of this initial cut:
- **Zero-padding**: `pad_number_with_zeros(42, 5) → "00042"`. Universal.
- **ISO date → localized date**: `(2026, 4, 20, "en") → "April 20, 2026"`,
  `(2026, 4, 20, "ko") → "2026년 4월 20일"`, etc.

Localized dates use simple nominative month names for each language.
Russian requires genitive (января, не январь) for dates; that form is
what the table ships. East Asian languages (ko/ja/zh) use numeric
months, so no month-name table is needed for those.
"""


def pad_number_with_zeros(value: Int, width: Int) -> String:
    if value < 0:
        return String(value)
    var raw = String(value)
    var raw_length = len(raw.as_bytes())
    if raw_length >= width:
        return raw
    var padded = String("")
    for _ in range(width - raw_length):
        padded += String("0")
    return padded + raw


struct IsoDate(Copyable, Movable):
    var year: Int
    var month: Int
    var day: Int

    def __init__(out self, year: Int, month: Int, day: Int):
        self.year = year
        self.month = month
        self.day = day

    def __init__(out self, *, copy: Self):
        self.year = copy.year
        self.month = copy.month
        self.day = copy.day

    def __init__(out self, *, deinit move: Self):
        self.year = move.year
        self.month = move.month
        self.day = move.day


def format_iso_date(date: IsoDate) -> String:
    return (
        String(date.year)
        + String("-") + pad_number_with_zeros(date.month, 2)
        + String("-") + pad_number_with_zeros(date.day, 2)
    )


def parse_iso_date(text: String) raises -> IsoDate:
    var bytes = text.as_bytes()
    if len(bytes) != 10:
        raise Error("parse_iso_date: expected YYYY-MM-DD")
    var year = 0
    for offset in range(4):
        year = year * 10 + (Int(bytes[offset]) - Int(ord("0")))
    var month = (Int(bytes[5]) - Int(ord("0"))) * 10 + (Int(bytes[6]) - Int(ord("0")))
    var day = (Int(bytes[8]) - Int(ord("0"))) * 10 + (Int(bytes[9]) - Int(ord("0")))
    return IsoDate(year, month, day)


def _english_month_name(month: Int) raises -> String:
    if month == 1: return String("January")
    if month == 2: return String("February")
    if month == 3: return String("March")
    if month == 4: return String("April")
    if month == 5: return String("May")
    if month == 6: return String("June")
    if month == 7: return String("July")
    if month == 8: return String("August")
    if month == 9: return String("September")
    if month == 10: return String("October")
    if month == 11: return String("November")
    if month == 12: return String("December")
    raise Error("month out of range")


def _spanish_month_name(month: Int) raises -> String:
    if month == 1: return String("enero")
    if month == 2: return String("febrero")
    if month == 3: return String("marzo")
    if month == 4: return String("abril")
    if month == 5: return String("mayo")
    if month == 6: return String("junio")
    if month == 7: return String("julio")
    if month == 8: return String("agosto")
    if month == 9: return String("septiembre")
    if month == 10: return String("octubre")
    if month == 11: return String("noviembre")
    if month == 12: return String("diciembre")
    raise Error("month out of range")


def _french_month_name(month: Int) raises -> String:
    if month == 1: return String("janvier")
    if month == 2: return String("février")
    if month == 3: return String("mars")
    if month == 4: return String("avril")
    if month == 5: return String("mai")
    if month == 6: return String("juin")
    if month == 7: return String("juillet")
    if month == 8: return String("août")
    if month == 9: return String("septembre")
    if month == 10: return String("octobre")
    if month == 11: return String("novembre")
    if month == 12: return String("décembre")
    raise Error("month out of range")


def _german_month_name(month: Int) raises -> String:
    if month == 1: return String("Januar")
    if month == 2: return String("Februar")
    if month == 3: return String("März")
    if month == 4: return String("April")
    if month == 5: return String("Mai")
    if month == 6: return String("Juni")
    if month == 7: return String("Juli")
    if month == 8: return String("August")
    if month == 9: return String("September")
    if month == 10: return String("Oktober")
    if month == 11: return String("November")
    if month == 12: return String("Dezember")
    raise Error("month out of range")


def _russian_month_name_genitive(month: Int) raises -> String:
    if month == 1: return String("января")
    if month == 2: return String("февраля")
    if month == 3: return String("марта")
    if month == 4: return String("апреля")
    if month == 5: return String("мая")
    if month == 6: return String("июня")
    if month == 7: return String("июля")
    if month == 8: return String("августа")
    if month == 9: return String("сентября")
    if month == 10: return String("октября")
    if month == 11: return String("ноября")
    if month == 12: return String("декабря")
    raise Error("month out of range")


def _arabic_month_name(month: Int) raises -> String:
    if month == 1: return String("يناير")
    if month == 2: return String("فبراير")
    if month == 3: return String("مارس")
    if month == 4: return String("أبريل")
    if month == 5: return String("مايو")
    if month == 6: return String("يونيو")
    if month == 7: return String("يوليو")
    if month == 8: return String("أغسطس")
    if month == 9: return String("سبتمبر")
    if month == 10: return String("أكتوبر")
    if month == 11: return String("نوفمبر")
    if month == 12: return String("ديسمبر")
    raise Error("month out of range")


def _hindi_month_name(month: Int) raises -> String:
    if month == 1: return String("जनवरी")
    if month == 2: return String("फरवरी")
    if month == 3: return String("मार्च")
    if month == 4: return String("अप्रैल")
    if month == 5: return String("मई")
    if month == 6: return String("जून")
    if month == 7: return String("जुलाई")
    if month == 8: return String("अगस्त")
    if month == 9: return String("सितंबर")
    if month == 10: return String("अक्टूबर")
    if month == 11: return String("नवंबर")
    if month == 12: return String("दिसंबर")
    raise Error("month out of range")


def _swahili_month_name(month: Int) raises -> String:
    if month == 1: return String("Januari")
    if month == 2: return String("Februari")
    if month == 3: return String("Machi")
    if month == 4: return String("Aprili")
    if month == 5: return String("Mei")
    if month == 6: return String("Juni")
    if month == 7: return String("Julai")
    if month == 8: return String("Agosti")
    if month == 9: return String("Septemba")
    if month == 10: return String("Oktoba")
    if month == 11: return String("Novemba")
    if month == 12: return String("Desemba")
    raise Error("month out of range")


def format_localized_date(date: IsoDate, language: String) raises -> String:
    var day_text = String(date.day)
    var year_text = String(date.year)
    if language == String("en"):
        return _english_month_name(date.month) + String(" ") + day_text + String(", ") + year_text
    if language == String("ko"):
        return year_text + String("년 ") + String(date.month) + String("월 ") + day_text + String("일")
    if language == String("ja"):
        return year_text + String("年") + String(date.month) + String("月") + day_text + String("日")
    if language == String("zh"):
        return year_text + String("年") + String(date.month) + String("月") + day_text + String("日")
    if language == String("es"):
        return day_text + String(" de ") + _spanish_month_name(date.month) + String(" de ") + year_text
    if language == String("fr"):
        return day_text + String(" ") + _french_month_name(date.month) + String(" ") + year_text
    if language == String("de"):
        return day_text + String(". ") + _german_month_name(date.month) + String(" ") + year_text
    if language == String("ru"):
        return day_text + String(" ") + _russian_month_name_genitive(date.month) + String(" ") + year_text
    if language == String("ar"):
        return day_text + String(" ") + _arabic_month_name(date.month) + String(" ") + year_text
    if language == String("hi"):
        return day_text + String(" ") + _hindi_month_name(date.month) + String(" ") + year_text
    if language == String("sw"):
        return day_text + String(" ") + _swahili_month_name(date.month) + String(" ") + year_text
    raise Error("format_localized_date: unsupported language")


def days_in_month(year: Int, month: Int) raises -> Int:
    if month == 1 or month == 3 or month == 5 or month == 7:
        return 31
    if month == 8 or month == 10 or month == 12:
        return 31
    if month == 4 or month == 6 or month == 9 or month == 11:
        return 30
    if month == 2:
        return 29 if is_leap_year(year) else 28
    raise Error("days_in_month: month out of range")


def is_leap_year(year: Int) -> Bool:
    return (year % 4 == 0 and year % 100 != 0) or year % 400 == 0


def day_of_week_iso(date: IsoDate) -> Int:
    """Return ISO 8601 day-of-week (Monday=1, Sunday=7) via Zeller's
    congruence on the proleptic Gregorian calendar."""
    var month = date.month
    var year = date.year
    if month < 3:
        month += 12
        year -= 1
    var year_in_century = year % 100
    var century = year // 100
    var zeller_value = (
        date.day
        + (13 * (month + 1)) // 5
        + year_in_century
        + year_in_century // 4
        + century // 4
        + 5 * century
    ) % 7
    if zeller_value == 0:
        return 6
    if zeller_value == 1:
        return 7
    return zeller_value - 1


def julian_day_number(date: IsoDate) -> Int:
    """Fliegel & Van Flandern formula for the proleptic Gregorian calendar."""
    var adjustment = (14 - date.month) // 12
    var shifted_year = date.year + 4800 - adjustment
    var shifted_month = date.month + 12 * adjustment - 3
    return (
        date.day
        + (153 * shifted_month + 2) // 5
        + 365 * shifted_year
        + shifted_year // 4
        - shifted_year // 100
        + shifted_year // 400
        - 32045
    )


def days_between_dates(left: IsoDate, right: IsoDate) -> Int:
    var difference = julian_day_number(left) - julian_day_number(right)
    return difference if difference >= 0 else -difference
