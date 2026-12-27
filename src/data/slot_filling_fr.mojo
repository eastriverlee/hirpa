"""French slot-filling with elision rules.

French elides certain short words before vowel-initial words — dropping
the final vowel and substituting an apostrophe. Most visible cases:

| Uneliged                  | Elided        |
|---------------------------|---------------|
| le arbre (the tree)       | l'arbre       |
| la amie (the friend)      | l'amie        |
| je ai (I have)            | j'ai          |
| ne est (is not)           | n'est         |
| que il (that he)          | qu'il         |

The elision trigger is **phonetic**: elision happens before a word that
starts with a spoken vowel. In writing, that correlates with starting
with one of `a e i o u y` (or accented variants: à â ä é è ê ë î ï ô ö
ù û ü ÿ) or — for some words — with a silent `h`. Silent-h detection
requires a dictionary; this module covers only the orthographic rule
(vowel-initial test) and leaves silent-h words as a future extension.

Scope: elision of `le / la / je / me / te / se / ce / ne / que`.
Out of scope: gender agreement beyond `le`/`la`, verb conjugation,
liaison (which is spoken-only).
"""

from std.random import random_si64

from src.data.tokenizer import _decode_utf8_codepoint


comptime UppercaseALatin = 0x0041
comptime LowercaseALatin = 0x0061
comptime CaseShift = 0x20


def _to_lowercase_codepoint(codepoint: Int) -> Int:
    if codepoint >= UppercaseALatin and codepoint <= UppercaseALatin + 25:
        return codepoint + CaseShift
    # Latin-1 Supplement uppercase À..Þ → lowercase à..þ (offset 0x20)
    if codepoint >= 0x00C0 and codepoint <= 0x00DE and codepoint != 0x00D7:
        return codepoint + CaseShift
    return codepoint


def _is_french_vowel_codepoint(codepoint: Int) -> Bool:
    var lowered = _to_lowercase_codepoint(codepoint)
    # Basic vowels a e i o u y
    if lowered == LowercaseALatin:
        return True
    if lowered == 0x0065:  # e
        return True
    if lowered == 0x0069:  # i
        return True
    if lowered == 0x006F:  # o
        return True
    if lowered == 0x0075:  # u
        return True
    if lowered == 0x0079:  # y
        return True
    # Accented vowels in Latin-1 Supplement
    # à á â ã ä å = 0x00E0..0x00E5
    if lowered >= 0x00E0 and lowered <= 0x00E5:
        return True
    # è é ê ë = 0x00E8..0x00EB
    if lowered >= 0x00E8 and lowered <= 0x00EB:
        return True
    # ì í î ï = 0x00EC..0x00EF
    if lowered >= 0x00EC and lowered <= 0x00EF:
        return True
    # ò ó ô õ ö = 0x00F2..0x00F6
    if lowered >= 0x00F2 and lowered <= 0x00F6:
        return True
    # ù ú û ü = 0x00F9..0x00FC
    if lowered >= 0x00F9 and lowered <= 0x00FC:
        return True
    # ÿ
    if lowered == 0x00FF:
        return True
    return False


def starts_with_french_vowel(word: String) raises -> Bool:
    var bytes = word.as_bytes()
    if len(bytes) == 0:
        return False
    var decoded = _decode_utf8_codepoint(word, 0)
    return _is_french_vowel_codepoint(decoded.codepoint)


def elide_short_word(short_word: String, noun: String) raises -> String:
    if not starts_with_french_vowel(noun):
        return short_word + String(" ") + noun
    var short_bytes = short_word.as_bytes()
    # Drop the final codepoint of short_word and append apostrophe + noun
    var offset = 0
    var trimmed = String("")
    while offset < len(short_bytes):
        var decoded = _decode_utf8_codepoint(short_word, offset)
        var next_offset = offset + decoded.byte_length
        if next_offset < len(short_bytes):
            trimmed += chr(decoded.codepoint)
        offset = next_offset
    return trimmed + String("'") + noun


def default_french_short_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("le"))
    bank.append(String("la"))
    bank.append(String("je"))
    bank.append(String("me"))
    bank.append(String("te"))
    bank.append(String("se"))
    bank.append(String("ce"))
    bank.append(String("ne"))
    bank.append(String("que"))
    return bank^


def default_french_noun_bank() -> List[String]:
    var bank = List[String]()
    # Vowel-initial (elision triggers)
    bank.append(String("arbre"))
    bank.append(String("amie"))
    bank.append(String("ami"))
    bank.append(String("école"))
    bank.append(String("homme"))
    bank.append(String("idée"))
    bank.append(String("enfant"))
    bank.append(String("eau"))
    bank.append(String("oiseau"))
    bank.append(String("élève"))
    # Consonant-initial (no elision)
    bank.append(String("chat"))
    bank.append(String("chien"))
    bank.append(String("livre"))
    bank.append(String("table"))
    bank.append(String("maison"))
    bank.append(String("fille"))
    bank.append(String("garçon"))
    bank.append(String("voiture"))
    bank.append(String("jardin"))
    bank.append(String("soleil"))
    return bank^


def _pick_random_entry(bank: List[String]) raises -> String:
    var last_index = len(bank) - 1
    var picked_index = Int(random_si64(0, Int64(last_index)))
    return String(bank[picked_index])


def generate_french_elided_phrase(
    short_word_bank: List[String],
    noun_bank: List[String],
) raises -> String:
    var short_word = _pick_random_entry(short_word_bank)
    var noun = _pick_random_entry(noun_bank)
    return elide_short_word(short_word, noun)
