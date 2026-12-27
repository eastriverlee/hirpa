"""Language-neutral cipher and transformation primitives.

Pure ASCII letter operations. Non-letter bytes pass through unchanged
so the ciphers compose cleanly with punctuation and digits.
"""


def caesar_shift(text: String, shift: Int) -> String:
    var normalized_shift = ((shift % 26) + 26) % 26
    var bytes = text.as_bytes()
    var result = String("")
    for index in range(len(bytes)):
        var byte_value = Int(bytes[index])
        if byte_value >= Int(ord("a")) and byte_value <= Int(ord("z")):
            var offset = byte_value - Int(ord("a"))
            var shifted = (offset + normalized_shift) % 26
            result += chr(Int(ord("a")) + shifted)
        elif byte_value >= Int(ord("A")) and byte_value <= Int(ord("Z")):
            var offset = byte_value - Int(ord("A"))
            var shifted = (offset + normalized_shift) % 26
            result += chr(Int(ord("A")) + shifted)
        else:
            result += chr(byte_value)
    return result


def rot13(text: String) -> String:
    return caesar_shift(text, 13)


def is_anagram(left: String, right: String) -> Bool:
    var left_bytes = left.as_bytes()
    var right_bytes = right.as_bytes()
    if len(left_bytes) != len(right_bytes):
        return False
    var left_counts = List[Int]()
    var right_counts = List[Int]()
    for _ in range(256):
        left_counts.append(0)
        right_counts.append(0)
    for index in range(len(left_bytes)):
        left_counts[Int(left_bytes[index])] += 1
        right_counts[Int(right_bytes[index])] += 1
    for byte_value in range(256):
        if left_counts[byte_value] != right_counts[byte_value]:
            return False
    return True


def are_brackets_balanced(text: String) -> Bool:
    var bytes = text.as_bytes()
    var stack = List[Int]()
    for index in range(len(bytes)):
        var byte_value = Int(bytes[index])
        if byte_value == Int(ord("(")) or byte_value == Int(ord("[")) or byte_value == Int(ord("{")):
            stack.append(byte_value)
        elif byte_value == Int(ord(")")):
            if len(stack) == 0 or stack[len(stack) - 1] != Int(ord("(")):
                return False
            _ = stack.pop()
        elif byte_value == Int(ord("]")):
            if len(stack) == 0 or stack[len(stack) - 1] != Int(ord("[")):
                return False
            _ = stack.pop()
        elif byte_value == Int(ord("}")):
            if len(stack) == 0 or stack[len(stack) - 1] != Int(ord("{")):
                return False
            _ = stack.pop()
    return len(stack) == 0


def dedup_consecutive(text: String) -> String:
    var bytes = text.as_bytes()
    if len(bytes) == 0:
        return String("")
    var result = String("")
    var previous_byte = -1
    for index in range(len(bytes)):
        var byte_value = Int(bytes[index])
        if byte_value != previous_byte:
            result += chr(byte_value)
            previous_byte = byte_value
    return result


def most_common_character(text: String) -> String:
    var bytes = text.as_bytes()
    if len(bytes) == 0:
        return String("")
    var counts = List[Int]()
    for _ in range(256):
        counts.append(0)
    for index in range(len(bytes)):
        counts[Int(bytes[index])] += 1
    var best_byte = Int(bytes[0])
    var best_count = counts[best_byte]
    for index in range(1, len(bytes)):
        var byte_value = Int(bytes[index])
        if counts[byte_value] > best_count:
            best_count = counts[byte_value]
            best_byte = byte_value
    return String(chr(best_byte))
