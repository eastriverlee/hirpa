"""Level 1.5 verifiable-task generators (Category A: deterministic char manipulation).

Each generator produces a `(question, answer)` pair where the answer is
computed by the same primitive the question describes — generation and
verification share the same code path. That makes these tasks infinitely
scalable with zero annotation and a trivially correct ground truth.

M4b initial scope: ASCII-only English tasks covering character count,
string length, repetition, reversal, and 1-indexed position query. The
Korean jamo-level, CJK stroke-count, and Devanagari matra tasks from
`ideas/data-verifiable-tasks.md` §A.2–A.5 are deferred until the
tokenizer's corpus-scan flow lands so we can draw from a multilingual
word bank.

Callers seed `std.random` before generating if they want reproducibility —
RNG state is global.
"""

from std.random import random_si64


struct VerifiableExample(Copyable, Movable):
    var question: String
    var answer: String

    fn __init__(out self, question: String, answer: String):
        self.question = question
        self.answer = answer


fn default_ascii_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("apple"))
    bank.append(String("banana"))
    bank.append(String("strawberry"))
    bank.append(String("orange"))
    bank.append(String("grape"))
    bank.append(String("mango"))
    bank.append(String("pineapple"))
    bank.append(String("peach"))
    bank.append(String("melon"))
    bank.append(String("cherry"))
    bank.append(String("lemon"))
    bank.append(String("coconut"))
    bank.append(String("hello"))
    bank.append(String("world"))
    bank.append(String("ocean"))
    bank.append(String("mountain"))
    bank.append(String("river"))
    bank.append(String("forest"))
    bank.append(String("garden"))
    bank.append(String("window"))
    return bank^


fn count_ascii_character(text: String, target: String) -> Int:
    var text_bytes = text.as_bytes()
    var target_bytes = target.as_bytes()
    if len(target_bytes) != 1:
        return 0
    var needle = target_bytes[0]
    var count = 0
    for index in range(len(text_bytes)):
        if text_bytes[index] == needle:
            count += 1
    return count


fn reverse_ascii(text: String) -> String:
    var reversed = String("")
    var bytes = text.as_bytes()
    for reverse_index in range(len(bytes) - 1, -1, -1):
        reversed += chr(Int(bytes[reverse_index]))
    return reversed


fn repeat_ascii(text: String, times: Int) -> String:
    var result = String("")
    for _ in range(times):
        result += text
    return result


fn ascii_character_at(text: String, position_one_indexed: Int) -> String:
    var bytes = text.as_bytes()
    if position_one_indexed < 1 or position_one_indexed > len(bytes):
        return String("")
    return String(chr(Int(bytes[position_one_indexed - 1])))


fn _pick_random_word(word_bank: List[String]) raises -> String:
    var last_index = len(word_bank) - 1
    var picked_index = Int(random_si64(0, Int64(last_index)))
    return String(word_bank[picked_index])


fn _pick_random_lowercase_letter() raises -> String:
    var offset = Int(random_si64(0, 25))
    return String(chr(ord("a") + offset))


fn generate_char_count_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var letter = _pick_random_lowercase_letter()
    var count = count_ascii_character(word, letter)
    var question = (
        String("How many '") + letter
        + String("' in '") + word
        + String("'? Answer with a number only.")
    )
    return VerifiableExample(question, String(count))


fn generate_length_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var length = len(word.as_bytes())
    var question = (
        String("How many characters are in '") + word
        + String("'? Answer with a number only.")
    )
    return VerifiableExample(question, String(length))


fn generate_repeat_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var times = Int(random_si64(2, 4))
    var repeated = repeat_ascii(word, times)
    var question = (
        String("Repeat '") + word
        + String("' ") + String(times)
        + String(" times with no separator.")
    )
    return VerifiableExample(question, repeated)


fn generate_reverse_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var reversed_word = reverse_ascii(word)
    var question = String("Reverse '") + word + String("' character by character.")
    return VerifiableExample(question, reversed_word)


fn generate_position_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var last_position = len(word.as_bytes())
    var position = Int(random_si64(1, Int64(last_position)))
    var character = ascii_character_at(word, position)
    var question = (
        String("What is the character at position ") + String(position)
        + String(" (1-indexed) of '") + word + String("'?")
    )
    return VerifiableExample(question, character)


comptime TaskKindCharCount = 0
comptime TaskKindLength = 1
comptime TaskKindRepeat = 2
comptime TaskKindReverse = 3
comptime TaskKindPosition = 4
comptime TaskKindCount = 5


fn generate_random_example(word_bank: List[String]) raises -> VerifiableExample:
    var task_kind = Int(random_si64(0, Int64(TaskKindCount - 1)))
    if task_kind == TaskKindCharCount:
        return generate_char_count_example(word_bank)
    if task_kind == TaskKindLength:
        return generate_length_example(word_bank)
    if task_kind == TaskKindRepeat:
        return generate_repeat_example(word_bank)
    if task_kind == TaskKindReverse:
        return generate_reverse_example(word_bank)
    return generate_position_example(word_bank)
