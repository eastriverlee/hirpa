"""Pure Mojo loader, validator, and deterministic verifiers for HIRPA seeds."""

from std.collections import Dict, List


comptime DefaultMaxSeedBytes = 768


def allowed_languages() -> List[String]:
    var items = List[String]()
    items.append(String("en"))
    items.append(String("ko"))
    items.append(String("zh"))
    items.append(String("ja"))
    items.append(String("es"))
    items.append(String("fr"))
    items.append(String("de"))
    items.append(String("ru"))
    items.append(String("ar"))
    items.append(String("hi"))
    items.append(String("sw"))
    return items^


def allowed_axes() -> List[String]:
    var items = List[String]()
    items.append(String("causal_discovery"))
    items.append(String("physical_intuition"))
    items.append(String("theory_of_mind"))
    items.append(String("epistemic_fortress"))
    items.append(String("epistemic_abstention"))
    items.append(String("self_correction"))
    items.append(String("analogy_isomorphism"))
    items.append(String("counterfactual_world"))
    items.append(String("pragmatic_dialogue"))
    items.append(String("byte_algo_structure"))
    items.append(String("native_script_mechanics"))
    items.append(String("problem_invention"))
    return items^


def allowed_verifiers() -> List[String]:
    var items = List[String]()
    items.append(String("ast_expr"))
    items.append(String("bit_ops"))
    items.append(String("causal_dag"))
    items.append(String("abstention"))
    items.append(String("fortress_obs"))
    items.append(String("consistency"))
    items.append(String("open_reasoning"))
    return items^


def allowed_role_tokens() -> List[String]:
    var items = List[String]()
    items.append(String("<narration>"))
    items.append(String("<speech>"))
    items.append(String("<thought>"))
    items.append(String("<action>"))
    items.append(String("<data>"))
    items.append(String("<search>"))
    items.append(String("<obs>"))
    items.append(String("<abstain>"))
    items.append(String("<answer>"))
    items.append(String("<EOS>"))
    return items^


def list_contains_string(items: List[String], target: String) -> Bool:
    for index in range(len(items)):
        if items[index] == target:
            return True
    return False


def is_expression_verifier(verifier: String) -> Bool:
    return (
        verifier == "ast_expr"
        or verifier == "bit_ops"
        or verifier == "causal_dag"
    )


def _is_ascii_alpha(byte_value: UInt8) -> Bool:
    return (byte_value >= UInt8(ord("a")) and byte_value <= UInt8(ord("z"))) or (
        byte_value >= UInt8(ord("A")) and byte_value <= UInt8(ord("Z"))
    )


def _is_ascii_lower(byte_value: UInt8) -> Bool:
    return byte_value >= UInt8(ord("a")) and byte_value <= UInt8(ord("z"))


def _is_ascii_digit(byte_value: UInt8) -> Bool:
    return byte_value >= UInt8(ord("0")) and byte_value <= UInt8(ord("9"))


def _is_ident_char(byte_value: UInt8) -> Bool:
    return (
        _is_ascii_alpha(byte_value)
        or _is_ascii_digit(byte_value)
        or byte_value == UInt8(ord("_"))
    )


def _is_role_tag_char(byte_value: UInt8) -> Bool:
    return _is_ident_char(byte_value) or byte_value == UInt8(ord(":"))


def _is_json_whitespace(byte_value: UInt8) -> Bool:
    return (
        byte_value == UInt8(ord(" "))
        or byte_value == UInt8(ord("\t"))
        or byte_value == UInt8(ord("\n"))
        or byte_value == UInt8(ord("\r"))
    )


def _hex_digit_value(byte_value: UInt8) raises -> Int:
    if byte_value >= UInt8(ord("0")) and byte_value <= UInt8(ord("9")):
        return Int(byte_value) - ord("0")
    if byte_value >= UInt8(ord("a")) and byte_value <= UInt8(ord("f")):
        return Int(byte_value) - ord("a") + 10
    if byte_value >= UInt8(ord("A")) and byte_value <= UInt8(ord("F")):
        return Int(byte_value) - ord("A") + 10
    raise Error("Invalid hex escape digit in JSON string")


def _append_utf8_codepoint(mut buffer: List[UInt8], codepoint: Int):
    if codepoint < 0x80:
        buffer.append(UInt8(codepoint))
    elif codepoint < 0x800:
        buffer.append(UInt8(0xC0 | (codepoint >> 6)))
        buffer.append(UInt8(0x80 | (codepoint & 0x3F)))
    elif codepoint < 0x10000:
        buffer.append(UInt8(0xE0 | (codepoint >> 12)))
        buffer.append(UInt8(0x80 | ((codepoint >> 6) & 0x3F)))
        buffer.append(UInt8(0x80 | (codepoint & 0x3F)))
    else:
        buffer.append(UInt8(0xF0 | (codepoint >> 18)))
        buffer.append(UInt8(0x80 | ((codepoint >> 12) & 0x3F)))
        buffer.append(UInt8(0x80 | ((codepoint >> 6) & 0x3F)))
        buffer.append(UInt8(0x80 | (codepoint & 0x3F)))


def _bytes_to_string(mut buffer: List[UInt8]) -> String:
    return String(unsafe_from_utf8=Span(buffer))


def _slice_bytes_to_string(source: String, start: Int, end: Int) -> String:
    var raw = source.as_bytes()
    var buffer = List[UInt8]()
    for index in range(start, end):
        buffer.append(raw[index])
    return _bytes_to_string(buffer)


def string_contains(haystack: String, needle: String) -> Bool:
    var hay = haystack.as_bytes()
    var ned = needle.as_bytes()
    if len(ned) == 0:
        return True
    if len(ned) > len(hay):
        return False
    for start in range(len(hay) - len(ned) + 1):
        var matched = True
        for offset in range(len(ned)):
            if hay[start + offset] != ned[offset]:
                matched = False
                break
        if matched:
            return True
    return False


def string_starts_with(text: String, prefix: String) -> Bool:
    var raw = text.as_bytes()
    var pre = prefix.as_bytes()
    if len(pre) > len(raw):
        return False
    for index in range(len(pre)):
        if raw[index] != pre[index]:
            return False
    return True


def string_ends_with(text: String, suffix: String) -> Bool:
    var raw = text.as_bytes()
    var suf = suffix.as_bytes()
    if len(suf) > len(raw):
        return False
    var start = len(raw) - len(suf)
    for index in range(len(suf)):
        if raw[start + index] != suf[index]:
            return False
    return True


def count_substring(haystack: String, needle: String) -> Int:
    var hay = haystack.as_bytes()
    var ned = needle.as_bytes()
    if len(ned) == 0 or len(ned) > len(hay):
        return 0
    var count = 0
    var position = 0
    while position <= len(hay) - len(ned):
        var matched = True
        for offset in range(len(ned)):
            if hay[position + offset] != ned[offset]:
                matched = False
                break
        if matched:
            count += 1
            position += len(ned)
        else:
            position += 1
    return count


def json_escape_string(text: String) -> String:
    var raw = text.as_bytes()
    var out = List[UInt8]()
    for index in range(len(raw)):
        var value = raw[index]
        if value == UInt8(ord('"')):
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord('"')))
        elif value == UInt8(ord("\\")):
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("\\")))
        elif value == UInt8(ord("\n")):
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("n")))
        elif value == UInt8(ord("\r")):
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("r")))
        elif value == UInt8(ord("\t")):
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("t")))
        else:
            out.append(value)
    return _bytes_to_string(out)


@fieldwise_init
struct BindingPair(Copyable, Movable):
    var name: String
    var value: Int

    def __init__(out self, *, copy: Self):
        self.name = copy.name.copy()
        self.value = copy.value


@fieldwise_init
struct CausalEdge(Copyable, Movable):
    var source: String
    var destination: String
    var weight: Int

    def __init__(out self, *, copy: Self):
        self.source = copy.source.copy()
        self.destination = copy.destination.copy()
        self.weight = copy.weight


struct ExprSpec(Copyable, Movable):
    var present: Bool
    var code: String
    var env: List[BindingPair]
    var has_expected: Bool
    var expected: Int
    var mode: String
    var edges: List[CausalEdge]
    var interventions: List[BindingPair]
    var query: String

    def __init__(out self):
        self.present = False
        self.code = String("")
        self.env = List[BindingPair]()
        self.has_expected = False
        self.expected = 0
        self.mode = String("binary")
        self.edges = List[CausalEdge]()
        self.interventions = List[BindingPair]()
        self.query = String("")

    def __init__(out self, *, copy: Self):
        self.present = copy.present
        self.code = copy.code.copy()
        self.env = copy.env.copy()
        self.has_expected = copy.has_expected
        self.expected = copy.expected
        self.mode = copy.mode.copy()
        self.edges = copy.edges.copy()
        self.interventions = copy.interventions.copy()
        self.query = copy.query.copy()


struct SeedEpisode(Copyable, Movable):
    var id: String
    var lang: String
    var script: String
    var axis: String
    var difficulty: Int
    var prompt: String
    var target: String
    var concepts: List[String]
    var verifier: String
    var expr: ExprSpec

    def __init__(
        out self,
        var id: String,
        var lang: String,
        var script: String,
        var axis: String,
        difficulty: Int,
        var prompt: String,
        var target: String,
        var concepts: List[String],
        var verifier: String,
        var expr: ExprSpec,
    ):
        self.id = id^
        self.lang = lang^
        self.script = script^
        self.axis = axis^
        self.difficulty = difficulty
        self.prompt = prompt^
        self.target = target^
        self.concepts = concepts^
        self.verifier = verifier^
        self.expr = expr^

    def __init__(out self, *, copy: Self):
        self.id = copy.id.copy()
        self.lang = copy.lang.copy()
        self.script = copy.script.copy()
        self.axis = copy.axis.copy()
        self.difficulty = copy.difficulty
        self.prompt = copy.prompt.copy()
        self.target = copy.target.copy()
        self.concepts = copy.concepts.copy()
        self.verifier = copy.verifier.copy()
        self.expr = copy.expr.copy()

    def byte_length(self) -> Int:
        return len(self.prompt.as_bytes()) + len(self.target.as_bytes())


struct _JsonCursor:
    var text: String
    var position: Int

    def __init__(out self, text: String):
        self.text = text.copy()
        self.position = 0

    def skip_whitespace(mut self):
        var raw = self.text.as_bytes()
        while self.position < len(raw) and _is_json_whitespace(raw[self.position]):
            self.position += 1

    def peek(mut self) -> UInt8:
        self.skip_whitespace()
        var raw = self.text.as_bytes()
        if self.position >= len(raw):
            return UInt8(0)
        return raw[self.position]

    def expect_byte(mut self, expected: UInt8) raises:
        var actual = self.peek()
        if actual != expected:
            raise Error("Unexpected JSON token at byte " + String(self.position))
        self.position += 1

    def parse_string(mut self) raises -> String:
        self.expect_byte(UInt8(ord('"')))
        var raw = self.text.as_bytes()
        var buffer = List[UInt8]()
        while self.position < len(raw):
            var current = raw[self.position]
            self.position += 1
            if current == UInt8(ord('"')):
                return _bytes_to_string(buffer)
            if current == UInt8(ord("\\")):
                if self.position >= len(raw):
                    raise Error("Unterminated escape in JSON string")
                var escaped = raw[self.position]
                self.position += 1
                if escaped == UInt8(ord('"')):
                    buffer.append(UInt8(ord('"')))
                elif escaped == UInt8(ord("\\")):
                    buffer.append(UInt8(ord("\\")))
                elif escaped == UInt8(ord("/")):
                    buffer.append(UInt8(ord("/")))
                elif escaped == UInt8(ord("b")):
                    buffer.append(UInt8(8))
                elif escaped == UInt8(ord("f")):
                    buffer.append(UInt8(12))
                elif escaped == UInt8(ord("n")):
                    buffer.append(UInt8(ord("\n")))
                elif escaped == UInt8(ord("r")):
                    buffer.append(UInt8(ord("\r")))
                elif escaped == UInt8(ord("t")):
                    buffer.append(UInt8(ord("\t")))
                elif escaped == UInt8(ord("u")):
                    if self.position + 4 > len(raw):
                        raise Error("Truncated unicode escape in JSON string")
                    var codepoint = 0
                    for offset in range(4):
                        codepoint = (codepoint << 4) | _hex_digit_value(
                            raw[self.position + offset]
                        )
                    self.position += 4
                    _append_utf8_codepoint(buffer, codepoint)
                else:
                    raise Error("Unsupported JSON string escape")
            else:
                buffer.append(current)
        raise Error("Unterminated JSON string")

    def parse_int_or_bool(mut self) raises -> Int:
        var next_byte = self.peek()
        var raw = self.text.as_bytes()
        if next_byte == UInt8(ord("t")):
            if self.position + 4 <= len(raw) and _slice_bytes_to_string(
                self.text, self.position, self.position + 4
            ) == "true":
                self.position += 4
                return 1
            raise Error("Invalid boolean literal in JSON")
        if next_byte == UInt8(ord("f")):
            if self.position + 5 <= len(raw) and _slice_bytes_to_string(
                self.text, self.position, self.position + 5
            ) == "false":
                self.position += 5
                return 0
            raise Error("Invalid boolean literal in JSON")

        var negative = False
        if raw[self.position] == UInt8(ord("-")):
            negative = True
            self.position += 1
        var start = self.position
        var accumulator = 0
        while self.position < len(raw) and _is_ascii_digit(raw[self.position]):
            accumulator = accumulator * 10 + (Int(raw[self.position]) - ord("0"))
            self.position += 1
        if self.position == start:
            raise Error("Expected integer at byte " + String(self.position))
        return -accumulator if negative else accumulator

    def parse_null(mut self) raises:
        self.skip_whitespace()
        var raw = self.text.as_bytes()
        if self.position + 4 <= len(raw) and _slice_bytes_to_string(
            self.text, self.position, self.position + 4
        ) == "null":
            self.position += 4
            return
        raise Error("Expected null in JSON")

    def parse_string_list(mut self) raises -> List[String]:
        var result = List[String]()
        self.expect_byte(UInt8(ord("[")))
        if self.peek() == UInt8(ord("]")):
            self.position += 1
            return result^
        while True:
            result.append(self.parse_string())
            var sep = self.peek()
            if sep == UInt8(ord(",")):
                self.position += 1
            elif sep == UInt8(ord("]")):
                self.position += 1
                break
            else:
                raise Error("Expected ',' or ']' in JSON string list")
        return result^

    def parse_binding_object(mut self) raises -> List[BindingPair]:
        var bindings = List[BindingPair]()
        self.expect_byte(UInt8(ord("{")))
        if self.peek() == UInt8(ord("}")):
            self.position += 1
            return bindings^
        while True:
            var name = self.parse_string()
            self.expect_byte(UInt8(ord(":")))
            var value = self.parse_int_or_bool()
            bindings.append(BindingPair(name^, value))
            var sep = self.peek()
            if sep == UInt8(ord(",")):
                self.position += 1
            elif sep == UInt8(ord("}")):
                self.position += 1
                break
            else:
                raise Error("Expected ',' or '}' in JSON binding object")
        return bindings^

    def parse_edge_list(mut self) raises -> List[CausalEdge]:
        var edges = List[CausalEdge]()
        self.expect_byte(UInt8(ord("[")))
        if self.peek() == UInt8(ord("]")):
            self.position += 1
            return edges^
        while True:
            self.expect_byte(UInt8(ord("[")))
            var source = self.parse_string()
            self.expect_byte(UInt8(ord(",")))
            var destination = self.parse_string()
            self.expect_byte(UInt8(ord(",")))
            var weight = self.parse_int_or_bool()
            self.expect_byte(UInt8(ord("]")))
            edges.append(CausalEdge(source^, destination^, weight))
            var sep = self.peek()
            if sep == UInt8(ord(",")):
                self.position += 1
            elif sep == UInt8(ord("]")):
                self.position += 1
                break
            else:
                raise Error("Expected ',' or ']' in causal edge list")
        return edges^

    def parse_expr_spec(mut self) raises -> ExprSpec:
        var spec = ExprSpec()
        if self.peek() == UInt8(ord("n")):
            self.parse_null()
            return spec^
        spec.present = True
        self.expect_byte(UInt8(ord("{")))
        if self.peek() == UInt8(ord("}")):
            self.position += 1
            return spec^
        while True:
            var key = self.parse_string()
            self.expect_byte(UInt8(ord(":")))
            if key == "code":
                spec.code = self.parse_string()
            elif key == "env":
                spec.env = self.parse_binding_object()
            elif key == "expected":
                spec.expected = self.parse_int_or_bool()
                spec.has_expected = True
            elif key == "mode":
                spec.mode = self.parse_string()
            elif key == "edges":
                spec.edges = self.parse_edge_list()
            elif key == "do":
                spec.interventions = self.parse_binding_object()
            elif key == "query":
                spec.query = self.parse_string()
            else:
                raise Error("Unexpected key inside expr object: " + key)
            var sep = self.peek()
            if sep == UInt8(ord(",")):
                self.position += 1
            elif sep == UInt8(ord("}")):
                self.position += 1
                break
            else:
                raise Error("Expected ',' or '}' in expr object")
        return spec^


def parse_seed_json_line(line: String) raises -> SeedEpisode:
    var cursor = _JsonCursor(line)
    cursor.expect_byte(UInt8(ord("{")))
    var id = String("")
    var lang = String("")
    var script = String("")
    var axis = String("")
    var difficulty = 0
    var prompt = String("")
    var target = String("")
    var concepts = List[String]()
    var verifier = String("")
    var expr = ExprSpec()
    var seen_keys = List[String]()

    while True:
        var key = cursor.parse_string()
        seen_keys.append(key.copy())
        cursor.expect_byte(UInt8(ord(":")))
        if key == "id":
            id = cursor.parse_string()
        elif key == "lang":
            lang = cursor.parse_string()
        elif key == "script":
            script = cursor.parse_string()
        elif key == "axis":
            axis = cursor.parse_string()
        elif key == "difficulty":
            difficulty = cursor.parse_int_or_bool()
        elif key == "prompt":
            prompt = cursor.parse_string()
        elif key == "target":
            target = cursor.parse_string()
        elif key == "concepts":
            concepts = cursor.parse_string_list()
        elif key == "verifier":
            verifier = cursor.parse_string()
        elif key == "expr":
            expr = cursor.parse_expr_spec()
        else:
            raise Error("Unexpected seed JSON key: " + key)

        var sep = cursor.peek()
        if sep == UInt8(ord(",")):
            cursor.position += 1
        elif sep == UInt8(ord("}")):
            cursor.position += 1
            break
        else:
            raise Error("Expected ',' or '}' in seed JSON object")

    if len(seen_keys) != 10:
        raise Error("Seed JSON must contain exactly 10 required keys")
    return SeedEpisode(
        id^, lang^, script^, axis^, difficulty, prompt^, target^, concepts^, verifier^, expr^
    )


struct _ExprParser:
    var code: String
    var position: Int
    var env: List[BindingPair]

    def __init__(out self, code: String, env: List[BindingPair]):
        self.code = code.copy()
        self.position = 0
        self.env = env.copy()

    def skip_spaces(mut self):
        var raw = self.code.as_bytes()
        while self.position < len(raw) and _is_json_whitespace(raw[self.position]):
            self.position += 1

    def match_literal(mut self, text: String) -> Bool:
        self.skip_spaces()
        var raw = self.code.as_bytes()
        var lit = text.as_bytes()
        if self.position + len(lit) > len(raw):
            return False
        for offset in range(len(lit)):
            if raw[self.position + offset] != lit[offset]:
                return False
        self.position += len(lit)
        return True

    def match_keyword(mut self, keyword: String) -> Bool:
        self.skip_spaces()
        var raw = self.code.as_bytes()
        var lit = keyword.as_bytes()
        if self.position + len(lit) > len(raw):
            return False
        for offset in range(len(lit)):
            if raw[self.position + offset] != lit[offset]:
                return False
        var end = self.position + len(lit)
        if end < len(raw) and _is_ident_char(raw[end]):
            return False
        self.position = end
        return True

    def parse_full(mut self) raises -> Int:
        var value = self.parse_ternary()
        self.skip_spaces()
        if self.position != len(self.code.as_bytes()):
            raise Error("Trailing characters in expr: " + self.code)
        return value

    def parse_ternary(mut self) raises -> Int:
        var body_value = self.parse_or()
        var saved = self.position
        if self.match_keyword("if"):
            var condition = self.parse_or()
            if not self.match_keyword("else"):
                raise Error("Expected 'else' in ternary expr")
            var else_value = self.parse_ternary()
            return body_value if condition != 0 else else_value
        self.position = saved
        return body_value

    def parse_or(mut self) raises -> Int:
        var left = self.parse_and()
        while True:
            var saved = self.position
            if self.match_keyword("or"):
                var right = self.parse_and()
                left = 1 if (left != 0 or right != 0) else 0
            else:
                self.position = saved
                break
        return left

    def parse_and(mut self) raises -> Int:
        var left = self.parse_not()
        while True:
            var saved = self.position
            if self.match_keyword("and"):
                var right = self.parse_not()
                left = 1 if (left != 0 and right != 0) else 0
            else:
                self.position = saved
                break
        return left

    def parse_not(mut self) raises -> Int:
        var saved = self.position
        if self.match_keyword("not"):
            return 1 if self.parse_not() == 0 else 0
        self.position = saved
        return self.parse_compare()

    def parse_compare(mut self) raises -> Int:
        var left = self.parse_bitor()
        var chained = True
        var saw_compare = False
        while True:
            var saved = self.position
            var op: String
            if self.match_literal("=="):
                op = String("==")
            elif self.match_literal("!="):
                op = String("!=")
            elif self.match_literal("<="):
                op = String("<=")
            elif self.match_literal(">="):
                op = String(">=")
            elif self.match_literal("<"):
                op = String("<")
            elif self.match_literal(">"):
                op = String(">")
            else:
                self.position = saved
                break
            saw_compare = True
            var right = self.parse_bitor()
            var ok: Bool
            if op == "==":
                ok = left == right
            elif op == "!=":
                ok = left != right
            elif op == "<=":
                ok = left <= right
            elif op == ">=":
                ok = left >= right
            elif op == "<":
                ok = left < right
            else:
                ok = left > right
            if not ok:
                chained = False
            left = right
        if not saw_compare:
            return left
        return 1 if chained else 0

    def parse_bitor(mut self) raises -> Int:
        var left = self.parse_bitxor()
        while self.match_literal("|"):
            left = left | self.parse_bitxor()
        return left

    def parse_bitxor(mut self) raises -> Int:
        var left = self.parse_bitand()
        while self.match_literal("^"):
            left = left ^ self.parse_bitand()
        return left

    def parse_bitand(mut self) raises -> Int:
        var left = self.parse_shift()
        while self.match_literal("&"):
            left = left & self.parse_shift()
        return left

    def parse_shift(mut self) raises -> Int:
        var left = self.parse_add()
        while True:
            var saved = self.position
            if self.match_literal("<<"):
                var shift_count = self.parse_add()
                if shift_count < 0 or shift_count > 32:
                    raise Error("Shift count out of safe range")
                left = left << shift_count
            elif self.match_literal(">>"):
                var shift_count = self.parse_add()
                if shift_count < 0 or shift_count > 32:
                    raise Error("Shift count out of safe range")
                left = left >> shift_count
            else:
                self.position = saved
                break
        return left

    def parse_add(mut self) raises -> Int:
        var left = self.parse_mul()
        while True:
            var saved = self.position
            if self.match_literal("+"):
                left = left + self.parse_mul()
            elif self.match_literal("-"):
                left = left - self.parse_mul()
            else:
                self.position = saved
                break
        return left

    def parse_mul(mut self) raises -> Int:
        var left = self.parse_unary()
        while True:
            var saved = self.position
            if self.match_literal("//"):
                var denom = self.parse_unary()
                if denom == 0:
                    raise Error("Division by zero in expr")
                var quotient = left // denom
                left = quotient
            elif self.match_literal("*"):
                var raw = self.code.as_bytes()
                if self.position < len(raw) and raw[self.position] == UInt8(ord("*")):
                    self.position = saved
                    break
                left = left * self.parse_unary()
            elif self.match_literal("%"):
                var denom = self.parse_unary()
                if denom == 0:
                    raise Error("Modulo by zero in expr")
                left = left % denom
            else:
                self.position = saved
                break
        return left

    def parse_unary(mut self) raises -> Int:
        var saved = self.position
        if self.match_literal("+"):
            return self.parse_unary()
        if self.match_literal("-"):
            return -self.parse_unary()
        if self.match_literal("~"):
            return ~self.parse_unary()
        self.position = saved
        return self.parse_power()

    def parse_power(mut self) raises -> Int:
        var base = self.parse_primary()
        var saved = self.position
        if self.match_literal("**"):
            var exponent = self.parse_unary()
            if exponent < 0 or exponent > 16:
                raise Error("Exponent out of safe range")
            var accumulator = 1
            for _ in range(exponent):
                accumulator *= base
            return accumulator
        self.position = saved
        return base

    def parse_primary(mut self) raises -> Int:
        self.skip_spaces()
        if self.position >= self.code.byte_length():
            raise Error("Unexpected end of expr")
        if self.match_literal("("):
            var inner = self.parse_ternary()
            if not self.match_literal(")"):
                raise Error("Unclosed parenthesis in expr")
            return inner
        if self.match_keyword("True"):
            return 1
        if self.match_keyword("False"):
            return 0
        var raw = self.code.as_bytes()
        if self.position + 2 <= len(raw) and raw[self.position] == UInt8(ord("0")) and (
            raw[self.position + 1] == UInt8(ord("x"))
            or raw[self.position + 1] == UInt8(ord("X"))
        ):
            self.position += 2
            var hex_val = 0
            while self.position < len(raw):
                var byte_val = raw[self.position]
                if (
                    (byte_val >= UInt8(ord("0")) and byte_val <= UInt8(ord("9")))
                    or (byte_val >= UInt8(ord("a")) and byte_val <= UInt8(ord("f")))
                    or (byte_val >= UInt8(ord("A")) and byte_val <= UInt8(ord("F")))
                ):
                    hex_val = (hex_val << 4) | _hex_digit_value(byte_val)
                    self.position += 1
                else:
                    break
            return hex_val
        if self.position + 2 <= len(raw) and raw[self.position] == UInt8(ord("0")) and (
            raw[self.position + 1] == UInt8(ord("b"))
            or raw[self.position + 1] == UInt8(ord("B"))
        ):
            self.position += 2
            var bin_val = 0
            while self.position < len(raw) and (
                raw[self.position] == UInt8(ord("0"))
                or raw[self.position] == UInt8(ord("1"))
            ):
                bin_val = (bin_val << 1) | (Int(raw[self.position]) - ord("0"))
                self.position += 1
            return bin_val
        if _is_ascii_digit(raw[self.position]):
            var value = 0
            while self.position < len(raw) and _is_ascii_digit(raw[self.position]):
                value = value * 10 + (Int(raw[self.position]) - ord("0"))
                self.position += 1
            return value
        if _is_ascii_alpha(raw[self.position]) or raw[self.position] == UInt8(ord("_")):
            var start = self.position
            while self.position < len(raw) and _is_ident_char(raw[self.position]):
                self.position += 1
            var ident = _slice_bytes_to_string(self.code, start, self.position)
            for index in range(len(self.env)):
                if self.env[index].name == ident:
                    return self.env[index].value
            raise Error("Unknown variable in expr: " + ident)
        raise Error("Unexpected character in expr: " + self.code)


def evaluate_safe_expr(spec: ExprSpec) raises -> Int:
    if spec.code.byte_length() == 0:
        raise Error("Expression spec requires non-empty 'code'")
    var parser = _ExprParser(spec.code, spec.env)
    return parser.parse_full()


def _append_unique_string(mut items: List[String], value: String):
    if not list_contains_string(items, value):
        items.append(value.copy())


def evaluate_causal_dag(spec: ExprSpec) raises -> Int:
    if spec.mode != "binary" and spec.mode != "linear":
        raise Error("Unsupported causal DAG mode: " + spec.mode)
    if spec.query.byte_length() == 0:
        raise Error("Causal DAG spec requires non-empty 'query'")

    var nodes = List[String]()
    var values = Dict[String, Int]()
    _append_unique_string(nodes, spec.query)

    for index in range(len(spec.interventions)):
        var binding = spec.interventions[index].copy()
        if spec.mode == "binary" and binding.value != 0 and binding.value != 1:
            raise Error("Binary causal intervention must be 0 or 1")
        _append_unique_string(nodes, binding.name)
        values[binding.name] = binding.value

    for index in range(len(spec.edges)):
        var edge = spec.edges[index].copy()
        if spec.mode == "binary" and edge.weight != 1 and edge.weight != -1:
            raise Error("Binary causal edge weight must be 1 or -1")
        _append_unique_string(nodes, edge.source)
        _append_unique_string(nodes, edge.destination)

    # Unintervened root nodes default to baseline 0 so do(effect) never back-propagates.
    for node_index in range(len(nodes)):
        var node = nodes[node_index].copy()
        if node in values:
            continue
        var has_parent = False
        for edge_index in range(len(spec.edges)):
            if spec.edges[edge_index].destination == node:
                has_parent = True
                break
        if not has_parent:
            values[node] = 0

    for _ in range(len(nodes) + 1):
        if spec.query in values:
            return values[spec.query]
        var progressed = False
        for node_index in range(len(nodes)):
            var node = nodes[node_index].copy()
            if node in values:
                continue
            var parent_count = 0
            var all_ready = True
            var linear_sum = 0
            var single_value = 0
            var single_weight = 1
            for edge_index in range(len(spec.edges)):
                if spec.edges[edge_index].destination != node:
                    continue
                parent_count += 1
                var source = spec.edges[edge_index].source.copy()
                if not (source in values):
                    all_ready = False
                    break
                var source_value = values[source]
                var weight = spec.edges[edge_index].weight
                linear_sum += source_value * weight
                single_value = source_value
                single_weight = weight
            if parent_count == 0 or not all_ready:
                continue
            if spec.mode == "linear":
                values[node] = linear_sum
            elif parent_count == 1:
                values[node] = single_value if single_weight == 1 else (1 - single_value)
            else:
                values[node] = 1 if linear_sum > 0 else 0
            progressed = True
        if not progressed:
            break
    raise Error("Cannot resolve causal query: " + spec.query)


def verify_expr_spec(verifier: String, spec: ExprSpec) raises:
    if not spec.present:
        raise Error("Expression verifier requires non-null expr")
    if not spec.has_expected:
        raise Error("Expression spec missing expected value")
    var actual: Int
    if verifier == "ast_expr" or verifier == "bit_ops":
        actual = evaluate_safe_expr(spec)
    elif verifier == "causal_dag":
        actual = evaluate_causal_dag(spec)
    else:
        raise Error("Verifier does not support expr: " + verifier)
    if actual != spec.expected:
        raise Error(
            "Expression mismatch: computed "
            + String(actual)
            + ", expected "
            + String(spec.expected)
        )


def _scan_disallowed_role_tags(text: String, allowed: List[String], label: String, mut errors: List[String]):
    var raw = text.as_bytes()
    var index = 0
    while index < len(raw):
        if raw[index] != UInt8(ord("<")):
            index += 1
            continue
        var cursor = index + 1
        if cursor < len(raw) and raw[cursor] == UInt8(ord("/")):
            cursor += 1
        if cursor >= len(raw) or not _is_ascii_alpha(raw[cursor]):
            index += 1
            continue
        while cursor < len(raw) and _is_role_tag_char(raw[cursor]):
            cursor += 1
        if cursor < len(raw) and raw[cursor] == UInt8(ord("/")):
            cursor += 1
        if cursor < len(raw) and raw[cursor] == UInt8(ord(">")):
            var tag = _slice_bytes_to_string(text, index, cursor + 1)
            if not list_contains_string(allowed, tag):
                errors.append("Disallowed role tag " + tag + " in " + label)
            index = cursor + 1
        else:
            index += 1


def validate_role_structure(prompt: String, target: String) -> List[String]:
    var errors = List[String]()
    if prompt.byte_length() == 0 or target.byte_length() == 0:
        errors.append(String("prompt and target must be non-empty"))
        return errors^
    var allowed = allowed_role_tokens()
    _scan_disallowed_role_tags(prompt, allowed, String("prompt"), errors)
    _scan_disallowed_role_tags(target, allowed, String("target"), errors)

    var starts_valid = False
    for index in range(len(allowed)):
        if allowed[index] != "<EOS>" and string_starts_with(prompt, allowed[index]):
            starts_valid = True
            break
    if not starts_valid:
        errors.append(String("prompt must start with a valid opening role token"))
    if string_contains(prompt, String("<EOS>")):
        errors.append(String("prompt must not contain <EOS>"))
    if not string_ends_with(target, String("<EOS>")):
        errors.append(String("target must end with <EOS>"))
    if count_substring(target, String("<EOS>")) != 1:
        errors.append(String("target must contain exactly one <EOS>"))
    return errors^


def _extract_four_digit_years(text: String) -> List[String]:
    var years = List[String]()
    var raw = text.as_bytes()
    var index = 0
    while index + 4 <= len(raw):
        var prev_is_digit = index > 0 and _is_ascii_digit(raw[index - 1])
        var next_is_digit = (index + 4 < len(raw)) and _is_ascii_digit(raw[index + 4])
        if (
            not prev_is_digit
            and not next_is_digit
            and _is_ascii_digit(raw[index])
            and _is_ascii_digit(raw[index + 1])
            and _is_ascii_digit(raw[index + 2])
            and _is_ascii_digit(raw[index + 3])
        ):
            var first = raw[index]
            var second = raw[index + 1]
            if first == UInt8(ord("1")) or (
                first == UInt8(ord("2")) and second == UInt8(ord("0"))
            ):
                years.append(_slice_bytes_to_string(text, index, index + 4))
            index += 4
        else:
            index += 1
    return years^


def has_ungrounded_trivia_year(prompt: String, target: String, verifier: String) -> Bool:
    if verifier == "abstention" or is_expression_verifier(verifier):
        return False
    var allowed_years = _extract_four_digit_years(prompt)
    var target_years = _extract_four_digit_years(target)
    for index in range(len(target_years)):
        if not list_contains_string(allowed_years, target_years[index]):
            return True
    return False


def validate_seed_episode(episode: SeedEpisode, max_utf8_bytes: Int = DefaultMaxSeedBytes) -> List[String]:
    var errors = List[String]()
    if not list_contains_string(allowed_languages(), episode.lang):
        errors.append("Unsupported language: " + episode.lang)
    if not list_contains_string(allowed_axes(), episode.axis):
        errors.append("Unsupported axis: " + episode.axis)
    if episode.difficulty < 1 or episode.difficulty > 3:
        errors.append("Invalid difficulty: " + String(episode.difficulty))
    if not list_contains_string(allowed_verifiers(), episode.verifier):
        errors.append("Unsupported verifier: " + episode.verifier)

    if len(episode.concepts) < 2 or len(episode.concepts) > 5:
        errors.append(String("concepts must contain 2-5 tags"))
    for index in range(len(episode.concepts)):
        var raw = episode.concepts[index].as_bytes()
        if len(raw) == 0:
            errors.append(String("concept tag must be non-empty"))
        for byte_index in range(len(raw)):
            var byte_val = raw[byte_index]
            if byte_val >= UInt8(ord("A")) and byte_val <= UInt8(ord("Z")):
                errors.append("concept tag must be lowercase: " + episode.concepts[index])
                break

    var role_errors = validate_role_structure(episode.prompt, episode.target)
    for index in range(len(role_errors)):
        errors.append(role_errors[index].copy())

    if episode.byte_length() > max_utf8_bytes:
        errors.append(
            "UTF-8 byte length "
            + String(episode.byte_length())
            + " exceeds "
            + String(max_utf8_bytes)
        )

    if is_expression_verifier(episode.verifier):
        try:
            verify_expr_spec(episode.verifier, episode.expr)
        except error:
            errors.append(String(error))
    elif episode.expr.present:
        errors.append("Non-expression verifier must have null expr: " + episode.verifier)

    if episode.verifier == "abstention":
        if not string_contains(episode.target, String("<abstain>")) or not string_contains(
            episode.target, String("UNKNOWN")
        ):
            errors.append(String("abstention target must contain <abstain> and UNKNOWN"))

    if has_ungrounded_trivia_year(episode.prompt, episode.target, episode.verifier):
        errors.append(String("target introduces ungrounded year outside prompt/<obs>"))
    return errors^


def load_seed_file(path: String) raises -> List[SeedEpisode]:
    var episodes = List[SeedEpisode]()
    with open(path, "r") as handle:
        var content = handle.read()
        var lines = content.split(String("\n"))
        for index in range(len(lines)):
            var line = String(lines[index])
            var raw = line.as_bytes()
            var has_content = False
            for byte_index in range(len(raw)):
                if not _is_json_whitespace(raw[byte_index]):
                    has_content = True
                    break
            if not has_content:
                continue
            var episode = parse_seed_json_line(line)
            var errors = validate_seed_episode(episode)
            if len(errors) > 0:
                raise Error(
                    path + ":" + String(index + 1) + " (" + episode.id + "): " + errors[0]
                )
            episodes.append(episode^)
    return episodes^


def load_seed_bank(seed_dir: String) raises -> List[SeedEpisode]:
    var episodes = List[SeedEpisode]()
    var langs = allowed_languages()
    for index in range(len(langs)):
        var file_path = seed_dir + "/" + langs[index] + ".jsonl"
        var lang_episodes = load_seed_file(file_path)
        for ep_index in range(len(lang_episodes)):
            episodes.append(lang_episodes[ep_index].copy())
    return episodes^


def count_cross_lingual_concepts(episodes: List[SeedEpisode]) raises -> Tuple[Int, Int]:
    var concept_langs = Dict[String, List[String]]()
    for index in range(len(episodes)):
        var lang = episodes[index].lang.copy()
        for c_index in range(len(episodes[index].concepts)):
            var concept = episodes[index].concepts[c_index].copy()
            if concept in concept_langs:
                var existing = concept_langs[concept].copy()
                if not list_contains_string(existing, lang):
                    existing.append(lang.copy())
                    concept_langs[concept] = existing^
            else:
                var fresh = List[String]()
                fresh.append(lang.copy())
                concept_langs[concept] = fresh^
    var unique_count = len(concept_langs)
    var shared_count = 0
    for entry in concept_langs.items():
        if len(entry.value) >= 2:
            shared_count += 1
    return (unique_count, shared_count)
