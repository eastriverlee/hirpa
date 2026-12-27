"""Number ↔ word conversion tables for 0–10 across 11 languages.

Used by verifiable-task generators for `generate_number_to_word` and
`generate_word_to_number` tasks. Scoped to 0–10 since:
- Bigger numbers compound predictably in most languages (eleven =
  ten-one, …) and re-learning those compositions from the pair tasks
  is more useful than memorizing single lexical forms.
- Korean has two parallel systems (Sino-Korean 영/일/이/… and Native
  한/둘/셋/…); we use Sino-Korean to stay consistent with the prompt
  templates in `prompt_variants.mojo` (오 더하기 삼, not 다섯 더하기 셋).
"""

def number_to_word(language_code: String, value: Int) raises -> String:
    if value < 0 or value > 10:
        raise Error("number_to_word: value out of supported 0..10 range")
    if language_code == String("en"):
        return _table_english()[value]
    if language_code == String("ko"):
        return _table_korean_sino()[value]
    if language_code == String("ja"):
        return _table_japanese()[value]
    if language_code == String("zh"):
        return _table_chinese()[value]
    if language_code == String("es"):
        return _table_spanish()[value]
    if language_code == String("fr"):
        return _table_french()[value]
    if language_code == String("de"):
        return _table_german()[value]
    if language_code == String("ru"):
        return _table_russian()[value]
    if language_code == String("ar"):
        return _table_arabic()[value]
    if language_code == String("hi"):
        return _table_hindi()[value]
    if language_code == String("sw"):
        return _table_swahili()[value]
    raise Error("number_to_word: unsupported language")


def word_to_number(language_code: String, word: String) raises -> Int:
    var table = _table_for_language(language_code)
    for value in range(len(table)):
        if String(table[value]) == word:
            return value
    raise Error("word_to_number: word not in table for language")


def _table_for_language(language_code: String) raises -> List[String]:
    if language_code == String("en"):
        return _table_english()
    if language_code == String("ko"):
        return _table_korean_sino()
    if language_code == String("ja"):
        return _table_japanese()
    if language_code == String("zh"):
        return _table_chinese()
    if language_code == String("es"):
        return _table_spanish()
    if language_code == String("fr"):
        return _table_french()
    if language_code == String("de"):
        return _table_german()
    if language_code == String("ru"):
        return _table_russian()
    if language_code == String("ar"):
        return _table_arabic()
    if language_code == String("hi"):
        return _table_hindi()
    if language_code == String("sw"):
        return _table_swahili()
    raise Error("_table_for_language: unsupported language")


def _build(
    zero: String, one: String, two: String, three: String, four: String,
    five: String, six: String, seven: String, eight: String,
    nine: String, ten: String,
) -> List[String]:
    var table = List[String]()
    table.append(zero)
    table.append(one)
    table.append(two)
    table.append(three)
    table.append(four)
    table.append(five)
    table.append(six)
    table.append(seven)
    table.append(eight)
    table.append(nine)
    table.append(ten)
    return table^


def _table_english() -> List[String]:
    return _build(
        String("zero"), String("one"), String("two"), String("three"),
        String("four"), String("five"), String("six"), String("seven"),
        String("eight"), String("nine"), String("ten"),
    )


def _table_korean_sino() -> List[String]:
    return _build(
        String("영"), String("일"), String("이"), String("삼"),
        String("사"), String("오"), String("육"), String("칠"),
        String("팔"), String("구"), String("십"),
    )


def _table_japanese() -> List[String]:
    return _build(
        String("零"), String("一"), String("二"), String("三"),
        String("四"), String("五"), String("六"), String("七"),
        String("八"), String("九"), String("十"),
    )


def _table_chinese() -> List[String]:
    return _build(
        String("零"), String("一"), String("二"), String("三"),
        String("四"), String("五"), String("六"), String("七"),
        String("八"), String("九"), String("十"),
    )


def _table_spanish() -> List[String]:
    return _build(
        String("cero"), String("uno"), String("dos"), String("tres"),
        String("cuatro"), String("cinco"), String("seis"), String("siete"),
        String("ocho"), String("nueve"), String("diez"),
    )


def _table_french() -> List[String]:
    return _build(
        String("zéro"), String("un"), String("deux"), String("trois"),
        String("quatre"), String("cinq"), String("six"), String("sept"),
        String("huit"), String("neuf"), String("dix"),
    )


def _table_german() -> List[String]:
    return _build(
        String("null"), String("eins"), String("zwei"), String("drei"),
        String("vier"), String("fünf"), String("sechs"), String("sieben"),
        String("acht"), String("neun"), String("zehn"),
    )


def _table_russian() -> List[String]:
    return _build(
        String("ноль"), String("один"), String("два"), String("три"),
        String("четыре"), String("пять"), String("шесть"), String("семь"),
        String("восемь"), String("девять"), String("десять"),
    )


def _table_arabic() -> List[String]:
    return _build(
        String("صفر"), String("واحد"), String("اثنان"), String("ثلاثة"),
        String("أربعة"), String("خمسة"), String("ستة"), String("سبعة"),
        String("ثمانية"), String("تسعة"), String("عشرة"),
    )


def _table_hindi() -> List[String]:
    return _build(
        String("शून्य"), String("एक"), String("दो"), String("तीन"),
        String("चार"), String("पाँच"), String("छह"), String("सात"),
        String("आठ"), String("नौ"), String("दस"),
    )


def _table_swahili() -> List[String]:
    return _build(
        String("sifuri"), String("moja"), String("mbili"), String("tatu"),
        String("nne"), String("tano"), String("sita"), String("saba"),
        String("nane"), String("tisa"), String("kumi"),
    )
