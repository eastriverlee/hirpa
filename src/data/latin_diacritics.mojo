"""Latin diacritic primitives for Spanish, French, and German tasks.

Western European languages share Latin script with a small set of
diacritical marks. This module handles:
- **Latin-1 Supplement** (U+00C0..U+00FF): `à á â ã ä å æ ç è é ê ë …`
  and their uppercase analogs.
- **Œ/œ** (U+0152/U+0153) — French ligature.
- **Ÿ** (U+0178) — completes the Latin-1 uppercase set.

The primary operation is **ASCII fallback conversion**: `café → cafe`,
`über → uber`, `señor → senor`, `straße → strasse`. Some characters
expand to multiple ASCII chars (æ → ae, œ → oe, ß → ss) — these
language-specific expansions are the de-facto transliteration
convention.

Scope: diacritic stripping and detection. Language-specific rules
beyond diacritics (Spanish gender agreement, French elision, German
compound splitting) are not implemented — those belong in
language-specific slot-filling modules later.
"""

from src.data.tokenizer import _decode_utf8_codepoint


def strip_diacritic_codepoint(codepoint: Int) raises -> String:
    # Latin-1 Supplement — lowercase
    if codepoint >= 0x00E0 and codepoint <= 0x00E5:
        return String("a")
    if codepoint == 0x00E6:
        return String("ae")
    if codepoint == 0x00E7:
        return String("c")
    if codepoint >= 0x00E8 and codepoint <= 0x00EB:
        return String("e")
    if codepoint >= 0x00EC and codepoint <= 0x00EF:
        return String("i")
    if codepoint == 0x00F1:
        return String("n")
    if codepoint >= 0x00F2 and codepoint <= 0x00F6:
        return String("o")
    if codepoint == 0x00F8:
        return String("o")
    if codepoint >= 0x00F9 and codepoint <= 0x00FC:
        return String("u")
    if codepoint == 0x00FD or codepoint == 0x00FF:
        return String("y")
    if codepoint == 0x00DF:
        return String("ss")
    if codepoint == 0x0153:
        return String("oe")
    # Latin-1 Supplement — uppercase
    if codepoint >= 0x00C0 and codepoint <= 0x00C5:
        return String("A")
    if codepoint == 0x00C6:
        return String("AE")
    if codepoint == 0x00C7:
        return String("C")
    if codepoint >= 0x00C8 and codepoint <= 0x00CB:
        return String("E")
    if codepoint >= 0x00CC and codepoint <= 0x00CF:
        return String("I")
    if codepoint == 0x00D1:
        return String("N")
    if codepoint >= 0x00D2 and codepoint <= 0x00D6:
        return String("O")
    if codepoint == 0x00D8:
        return String("O")
    if codepoint >= 0x00D9 and codepoint <= 0x00DC:
        return String("U")
    if codepoint == 0x00DD:
        return String("Y")
    if codepoint == 0x0152:
        return String("OE")
    if codepoint == 0x0178:
        return String("Y")
    # Not a recognized diacritic — return original codepoint unchanged
    return String(chr(codepoint))


def has_diacritic(codepoint: Int) -> Bool:
    # Recognized: Latin-1 Supplement letters (U+00C0..U+00FF minus ×, ÷)
    # plus Œ/œ/Ÿ.
    if codepoint >= 0x00C0 and codepoint <= 0x00FF:
        return codepoint != 0x00D7 and codepoint != 0x00F7
    if codepoint == 0x0152 or codepoint == 0x0153 or codepoint == 0x0178:
        return True
    return False


def strip_diacritics(text: String) raises -> String:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var result = String("")
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        result += strip_diacritic_codepoint(decoded.codepoint)
        offset += decoded.byte_length
    return result^


def count_diacritics(text: String) raises -> Int:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var count = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if has_diacritic(decoded.codepoint):
            count += 1
        offset += decoded.byte_length
    return count
