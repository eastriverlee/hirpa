"""Prompt/answer template variants for task generators.

Each `PromptVariant` is a paired (prompt_template, answer_template) —
the prompt determines how the answer is formatted, and both share
placeholder slots filled at generation time. A task picks a variant
uniformly at random so the model sees the same underlying problem
asked in many surface forms within and across languages.

Korean particle placeholders (`{은는}`, `{이가}`, `{을를}`, `{과와}`)
are resolved by looking at the character that appears immediately
before them in the filled text — either a Korean syllable (jongseong
check) or an arabic digit (Sino-Korean reading table).
"""

from std.random import random_si64


def _last_char_has_batchim(text: String) -> Bool:
    """Does the last character of `text` end in a batchim?

    Handles:
    - Korean syllables (U+AC00..U+D7A3): `(codepoint - 0xAC00) % 28 != 0`.
    - Arabic digit strings: Sino-Korean reading of the final digit.
      Multi-digit numbers ending in 0 read as 십/백/천/만 (all batchim).
    """
    var bytes = text.as_bytes()
    var length = len(bytes)
    if length == 0:
        return False

    if length >= 3:
        var byte0 = Int(bytes[length - 3])
        var byte1 = Int(bytes[length - 2])
        var byte2 = Int(bytes[length - 1])
        if byte0 >= 0xE0 and byte0 <= 0xEF:
            var codepoint = (
                ((byte0 & 0x0F) << 12)
                | ((byte1 & 0x3F) << 6)
                | (byte2 & 0x3F)
            )
            if codepoint >= 0xAC00 and codepoint <= 0xD7A3:
                return ((codepoint - 0xAC00) % 28) != 0

    var last_byte = Int(bytes[length - 1])
    if last_byte >= 0x30 and last_byte <= 0x39:
        var last_digit = last_byte - 0x30
        if last_digit == 0:
            return True
        if last_digit == 1 or last_digit == 3 or last_digit == 6:
            return True
        if last_digit == 7 or last_digit == 8:
            return True
        return False

    return False


def eun_neun(previous: String) -> String:
    return String("은") if _last_char_has_batchim(previous) else String("는")


def i_ga(previous: String) -> String:
    return String("이") if _last_char_has_batchim(previous) else String("가")


def eul_reul(previous: String) -> String:
    return String("을") if _last_char_has_batchim(previous) else String("를")


def wa_gwa(previous: String) -> String:
    return String("과") if _last_char_has_batchim(previous) else String("와")


struct PromptVariant(Copyable, Movable):
    var prompt_template: String
    var answer_template: String

    def __init__(
        out self,
        var prompt_template: String,
        var answer_template: String,
    ):
        self.prompt_template = prompt_template^
        self.answer_template = answer_template^

    def __init__(out self, *, copy: Self):
        self.prompt_template = String(copy.prompt_template)
        self.answer_template = String(copy.answer_template)

    def __init__(out self, *, deinit move: Self):
        self.prompt_template = move.prompt_template^
        self.answer_template = move.answer_template^


def _append_bytes(mut buffer: List[UInt8], text: String):
    var raw = text.as_bytes()
    for index in range(len(raw)):
        buffer.append(raw[index])


def _substitute_all(
    text: String, placeholder: String, replacement: String
) -> String:
    var text_bytes = text.as_bytes()
    var placeholder_bytes = placeholder.as_bytes()
    var placeholder_length = len(placeholder_bytes)
    var buffer = List[UInt8]()
    var offset = 0
    while offset < len(text_bytes):
        if offset + placeholder_length <= len(text_bytes):
            var matches = True
            for inner_offset in range(placeholder_length):
                if text_bytes[offset + inner_offset] != placeholder_bytes[inner_offset]:
                    matches = False
                    break
            if matches:
                _append_bytes(buffer, replacement)
                offset += placeholder_length
                continue
        buffer.append(text_bytes[offset])
        offset += 1
    return String(unsafe_from_utf8=Span(buffer))


def _fill_korean_particles(text: String) -> String:
    """Replace `{은는}` / `{이가}` / `{을를}` / `{과와}` by looking at the
    text accumulated so far (preceding character decides batchim)."""
    var text_bytes = text.as_bytes()
    var length = len(text_bytes)
    var eun_neun_bytes = String("{은는}").as_bytes()
    var i_ga_bytes = String("{이가}").as_bytes()
    var eul_reul_bytes = String("{을를}").as_bytes()
    var wa_gwa_bytes = String("{과와}").as_bytes()
    var marker_length = len(eun_neun_bytes)

    var buffer = List[UInt8]()
    var offset = 0
    while offset < length:
        if offset + marker_length <= length:
            var is_eun_neun = True
            var is_i_ga = True
            var is_eul_reul = True
            var is_wa_gwa = True
            for inner_offset in range(marker_length):
                var byte_at_offset = text_bytes[offset + inner_offset]
                if byte_at_offset != eun_neun_bytes[inner_offset]:
                    is_eun_neun = False
                if byte_at_offset != i_ga_bytes[inner_offset]:
                    is_i_ga = False
                if byte_at_offset != eul_reul_bytes[inner_offset]:
                    is_eul_reul = False
                if byte_at_offset != wa_gwa_bytes[inner_offset]:
                    is_wa_gwa = False
            if is_eun_neun:
                var so_far = String(unsafe_from_utf8=Span(buffer))
                _append_bytes(buffer, eun_neun(so_far))
                offset += marker_length
                continue
            if is_i_ga:
                var so_far = String(unsafe_from_utf8=Span(buffer))
                _append_bytes(buffer, i_ga(so_far))
                offset += marker_length
                continue
            if is_eul_reul:
                var so_far = String(unsafe_from_utf8=Span(buffer))
                _append_bytes(buffer, eul_reul(so_far))
                offset += marker_length
                continue
            if is_wa_gwa:
                var so_far = String(unsafe_from_utf8=Span(buffer))
                _append_bytes(buffer, wa_gwa(so_far))
                offset += marker_length
                continue
        buffer.append(text_bytes[offset])
        offset += 1
    return String(unsafe_from_utf8=Span(buffer))


def fill_binary_variant(
    variant: PromptVariant,
    left_value: Int,
    right_value: Int,
    result_value: Int,
) -> Tuple[String, String]:
    var left_text = String(left_value)
    var right_text = String(right_value)
    var result_text = String(result_value)

    var prompt = _substitute_all(variant.prompt_template, String("{left}"), left_text)
    prompt = _substitute_all(prompt, String("{right}"), right_text)
    prompt = _substitute_all(prompt, String("{result}"), result_text)
    prompt = _fill_korean_particles(prompt)

    var answer = _substitute_all(variant.answer_template, String("{left}"), left_text)
    answer = _substitute_all(answer, String("{right}"), right_text)
    answer = _substitute_all(answer, String("{result}"), result_text)
    answer = _fill_korean_particles(answer)

    return (prompt, answer)


def fill_unary_variant(
    variant: PromptVariant,
    value: Int,
    result_text: String,
) -> Tuple[String, String]:
    var value_text = String(value)
    var prompt = _substitute_all(variant.prompt_template, String("{value}"), value_text)
    prompt = _substitute_all(prompt, String("{result}"), result_text)
    prompt = _fill_korean_particles(prompt)
    var answer = _substitute_all(variant.answer_template, String("{value}"), value_text)
    answer = _substitute_all(answer, String("{result}"), result_text)
    answer = _fill_korean_particles(answer)
    return (prompt, answer)


def pick_random_variant(variants: List[PromptVariant]) raises -> PromptVariant:
    var last_index = len(variants) - 1
    var picked_index = Int(random_si64(0, Int64(last_index)))
    return variants[picked_index].copy()


def addition_variants(language_code: String) raises -> List[PromptVariant]:
    var variants = List[PromptVariant]()
    if language_code == String("en"):
        variants.append(PromptVariant(
            String("What is {left} + {right}? Answer with a number only."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} plus {right} equals?"),
            String("The answer is {result}."),
        ))
        variants.append(PromptVariant(
            String("Add {left} and {right}. What do you get?"),
            String("{result}."),
        ))
        return variants^
    if language_code == String("ko"):
        variants.append(PromptVariant(
            String("{left} + {right} = ? 숫자만 답하세요."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} 더하기 {right}{은는} 얼마인가요?"),
            String("{result}입니다."),
        ))
        variants.append(PromptVariant(
            String("{left}{과와} {right}{을를} 더하면?"),
            String("답은 {result}입니다."),
        ))
        return variants^
    if language_code == String("ja"):
        variants.append(PromptVariant(
            String("{left} + {right} は? 数字のみで答えてください。"),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left}たす{right}はいくつですか?"),
            String("{result}です。"),
        ))
        variants.append(PromptVariant(
            String("{left}と{right}をたすと?"),
            String("答えは{result}です。"),
        ))
        return variants^
    if language_code == String("zh"):
        variants.append(PromptVariant(
            String("{left} + {right} 等于多少? 只回答数字。"),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left}加{right}等于多少?"),
            String("{result}。"),
        ))
        variants.append(PromptVariant(
            String("{left}与{right}的和是多少?"),
            String("答案是{result}。"),
        ))
        return variants^
    if language_code == String("es"):
        variants.append(PromptVariant(
            String("¿Cuánto es {left} + {right}? Responda solo con un número."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("¿{left} más {right} cuánto es?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Suma {left} y {right}. ¿El resultado?"),
            String("La respuesta es {result}."),
        ))
        return variants^
    if language_code == String("fr"):
        variants.append(PromptVariant(
            String("Combien font {left} + {right} ? Répondez uniquement par un nombre."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("Combien font {left} plus {right} ?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Additionnez {left} et {right}. Quel est le résultat ?"),
            String("La réponse est {result}."),
        ))
        return variants^
    if language_code == String("de"):
        variants.append(PromptVariant(
            String("Was ist {left} + {right}? Antworten Sie nur mit einer Zahl."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("Wie viel ist {left} plus {right}?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Addiere {left} und {right}. Was kommt heraus?"),
            String("Die Antwort ist {result}."),
        ))
        return variants^
    if language_code == String("ru"):
        variants.append(PromptVariant(
            String("Сколько будет {left} + {right}? Ответьте только числом."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("Сколько будет {left} плюс {right}?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Сложите {left} и {right}. Что получится?"),
            String("Ответ: {result}."),
        ))
        return variants^
    if language_code == String("ar"):
        variants.append(PromptVariant(
            String("كم يساوي {left} + {right}؟ أجب برقم فقط."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} زائد {right} يساوي كم؟"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("اجمع {left} و {right}. ما هو الناتج؟"),
            String("الجواب هو {result}."),
        ))
        return variants^
    if language_code == String("hi"):
        variants.append(PromptVariant(
            String("{left} + {right} का उत्तर क्या है? केवल संख्या में उत्तर दें।"),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} जमा {right} कितना होता है?"),
            String("{result}।"),
        ))
        variants.append(PromptVariant(
            String("{left} और {right} को जोड़ें। परिणाम क्या है?"),
            String("उत्तर {result} है।"),
        ))
        return variants^
    if language_code == String("sw"):
        variants.append(PromptVariant(
            String("Jumla ya {left} + {right} ni ngapi? Jibu kwa nambari tu."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} jumlisha {right} ni sawa na?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Ongeza {left} na {right}. Matokeo ni nini?"),
            String("Jibu ni {result}."),
        ))
        return variants^
    raise Error("addition_variants: unsupported language")


def subtraction_variants(language_code: String) raises -> List[PromptVariant]:
    var variants = List[PromptVariant]()
    if language_code == String("en"):
        variants.append(PromptVariant(
            String("What is {left} - {right}? Answer with a number only."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} minus {right} equals?"),
            String("The answer is {result}."),
        ))
        variants.append(PromptVariant(
            String("Subtract {right} from {left}. What's the result?"),
            String("{result}."),
        ))
        return variants^
    if language_code == String("ko"):
        variants.append(PromptVariant(
            String("{left} - {right} = ? 숫자만 답하세요."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left}에서 {right}{을를} 빼면 얼마인가요?"),
            String("{result}입니다."),
        ))
        variants.append(PromptVariant(
            String("{left} 빼기 {right}{은는}?"),
            String("답은 {result}입니다."),
        ))
        return variants^
    if language_code == String("ja"):
        variants.append(PromptVariant(
            String("{left} - {right} は? 数字のみで答えてください。"),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left}ひく{right}はいくつですか?"),
            String("{result}です。"),
        ))
        variants.append(PromptVariant(
            String("{left}から{right}をひくと?"),
            String("答えは{result}です。"),
        ))
        return variants^
    if language_code == String("zh"):
        variants.append(PromptVariant(
            String("{left} - {right} 等于多少? 只回答数字。"),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left}减{right}等于多少?"),
            String("{result}。"),
        ))
        variants.append(PromptVariant(
            String("从{left}中减去{right}是多少?"),
            String("答案是{result}。"),
        ))
        return variants^
    if language_code == String("es"):
        variants.append(PromptVariant(
            String("¿Cuánto es {left} - {right}? Responda solo con un número."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("¿{left} menos {right} cuánto es?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Resta {right} de {left}. ¿Cuál es el resultado?"),
            String("La respuesta es {result}."),
        ))
        return variants^
    if language_code == String("fr"):
        variants.append(PromptVariant(
            String("Combien font {left} - {right} ? Répondez uniquement par un nombre."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("Combien font {left} moins {right} ?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Soustrayez {right} de {left}. Quel est le résultat ?"),
            String("La réponse est {result}."),
        ))
        return variants^
    if language_code == String("de"):
        variants.append(PromptVariant(
            String("Was ist {left} - {right}? Antworten Sie nur mit einer Zahl."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("Wie viel ist {left} minus {right}?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Subtrahiere {right} von {left}. Was kommt heraus?"),
            String("Die Antwort ist {result}."),
        ))
        return variants^
    if language_code == String("ru"):
        variants.append(PromptVariant(
            String("Сколько будет {left} - {right}? Ответьте только числом."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("Сколько будет {left} минус {right}?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Вычтите {right} из {left}. Что получится?"),
            String("Ответ: {result}."),
        ))
        return variants^
    if language_code == String("ar"):
        variants.append(PromptVariant(
            String("كم يساوي {left} - {right}؟ أجب برقم فقط."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} ناقص {right} يساوي كم؟"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("اطرح {right} من {left}. ما هو الناتج؟"),
            String("الجواب هو {result}."),
        ))
        return variants^
    if language_code == String("hi"):
        variants.append(PromptVariant(
            String("{left} - {right} का उत्तर क्या है? केवल संख्या में उत्तर दें।"),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} में से {right} घटाने पर कितना होगा?"),
            String("{result}।"),
        ))
        variants.append(PromptVariant(
            String("{left} से {right} घटाएँ। परिणाम क्या है?"),
            String("उत्तर {result} है।"),
        ))
        return variants^
    if language_code == String("sw"):
        variants.append(PromptVariant(
            String("{left} - {right} ni ngapi? Jibu kwa nambari tu."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} toa {right} ni sawa na?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Toa {right} kutoka {left}. Matokeo ni nini?"),
            String("Jibu ni {result}."),
        ))
        return variants^
    raise Error("subtraction_variants: unsupported language")


def multiplication_variants(language_code: String) raises -> List[PromptVariant]:
    var variants = List[PromptVariant]()
    if language_code == String("en"):
        variants.append(PromptVariant(
            String("What is {left} × {right}? Answer with a number only."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} times {right} equals?"),
            String("The answer is {result}."),
        ))
        variants.append(PromptVariant(
            String("Multiply {left} by {right}. What do you get?"),
            String("{result}."),
        ))
        return variants^
    if language_code == String("ko"):
        variants.append(PromptVariant(
            String("{left} × {right} = ? 숫자만 답하세요."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} 곱하기 {right}{은는} 얼마인가요?"),
            String("{result}입니다."),
        ))
        variants.append(PromptVariant(
            String("{left}에 {right}{을를} 곱하면?"),
            String("답은 {result}입니다."),
        ))
        return variants^
    if language_code == String("ja"):
        variants.append(PromptVariant(
            String("{left} × {right} は? 数字のみで答えてください。"),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left}かける{right}はいくつですか?"),
            String("{result}です。"),
        ))
        variants.append(PromptVariant(
            String("{left}と{right}をかけると?"),
            String("答えは{result}です。"),
        ))
        return variants^
    if language_code == String("zh"):
        variants.append(PromptVariant(
            String("{left} × {right} 等于多少? 只回答数字。"),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left}乘{right}等于多少?"),
            String("{result}。"),
        ))
        variants.append(PromptVariant(
            String("{left}与{right}的积是多少?"),
            String("答案是{result}。"),
        ))
        return variants^
    if language_code == String("es"):
        variants.append(PromptVariant(
            String("¿Cuánto es {left} × {right}? Responda solo con un número."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("¿{left} por {right} cuánto es?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Multiplica {left} por {right}. ¿El resultado?"),
            String("La respuesta es {result}."),
        ))
        return variants^
    if language_code == String("fr"):
        variants.append(PromptVariant(
            String("Combien font {left} × {right} ? Répondez uniquement par un nombre."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("Combien font {left} fois {right} ?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Multipliez {left} par {right}. Quel est le résultat ?"),
            String("La réponse est {result}."),
        ))
        return variants^
    if language_code == String("de"):
        variants.append(PromptVariant(
            String("Was ist {left} × {right}? Antworten Sie nur mit einer Zahl."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("Wie viel ist {left} mal {right}?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Multipliziere {left} mit {right}. Was kommt heraus?"),
            String("Die Antwort ist {result}."),
        ))
        return variants^
    if language_code == String("ru"):
        variants.append(PromptVariant(
            String("Сколько будет {left} × {right}? Ответьте только числом."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("Сколько будет {left} умножить на {right}?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Умножьте {left} на {right}. Что получится?"),
            String("Ответ: {result}."),
        ))
        return variants^
    if language_code == String("ar"):
        variants.append(PromptVariant(
            String("كم يساوي {left} × {right}؟ أجب برقم فقط."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} ضرب {right} يساوي كم؟"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("اضرب {left} في {right}. ما هو الناتج؟"),
            String("الجواب هو {result}."),
        ))
        return variants^
    if language_code == String("hi"):
        variants.append(PromptVariant(
            String("{left} × {right} का उत्तर क्या है? केवल संख्या में उत्तर दें।"),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} गुणा {right} कितना होता है?"),
            String("{result}।"),
        ))
        variants.append(PromptVariant(
            String("{left} को {right} से गुणा करें। परिणाम क्या है?"),
            String("उत्तर {result} है।"),
        ))
        return variants^
    if language_code == String("sw"):
        variants.append(PromptVariant(
            String("{left} × {right} ni ngapi? Jibu kwa nambari tu."),
            String("{result}"),
        ))
        variants.append(PromptVariant(
            String("{left} mara {right} ni sawa na?"),
            String("{result}."),
        ))
        variants.append(PromptVariant(
            String("Zidisha {left} kwa {right}. Matokeo ni nini?"),
            String("Jibu ni {result}."),
        ))
        return variants^
    raise Error("multiplication_variants: unsupported language")
