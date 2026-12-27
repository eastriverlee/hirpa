"""Language-agnostic arithmetic and digit-manipulation primitives.

Pure numeric operations — no language, no lexical knowledge. The model
learns to connect digit strings to arithmetic structure. Prompt
framing (which language's wording surrounds the operation) lives in
the task generators; the primitives here take and return integers or
digit-only strings.

Scope: basic binary arithmetic (add/subtract/multiply) plus single-
integer digit operations (sum, reverse, sort, count, max/min,
palindrome check). Division is left out until we decide on remainder
format. Prime testing and base conversion live in a separate future
module if we want them.
"""


def sum_of_digits(value: Int) -> Int:
    var absolute_value = value if value >= 0 else -value
    var total = 0
    var remaining = absolute_value
    if remaining == 0:
        return 0
    while remaining > 0:
        total += remaining % 10
        remaining = remaining // 10
    return total


def count_digits(value: Int) -> Int:
    var absolute_value = value if value >= 0 else -value
    if absolute_value == 0:
        return 1
    var remaining = absolute_value
    var count = 0
    while remaining > 0:
        count += 1
        remaining = remaining // 10
    return count


def reverse_digits_string(value: Int) raises -> String:
    if value < 0:
        raise Error("reverse_digits_string: negative not supported")
    if value == 0:
        return String("0")
    var remaining = value
    var result = String("")
    while remaining > 0:
        result += chr(Int(ord("0")) + (remaining % 10))
        remaining = remaining // 10
    return result


def sorted_digits_ascending_string(value: Int) raises -> String:
    if value < 0:
        raise Error("sorted_digits_ascending_string: negative not supported")
    if value == 0:
        return String("0")
    var digits = List[Int]()
    var remaining = value
    while remaining > 0:
        digits.append(remaining % 10)
        remaining = remaining // 10
    # Insertion sort ascending
    for i in range(1, len(digits)):
        var current = digits[i]
        var j = i - 1
        while j >= 0 and digits[j] > current:
            digits[j + 1] = digits[j]
            j -= 1
        digits[j + 1] = current
    var result = String("")
    for digit_index in range(len(digits)):
        result += chr(Int(ord("0")) + digits[digit_index])
    return result


def max_digit(value: Int) raises -> Int:
    if value < 0:
        raise Error("max_digit: negative not supported")
    if value == 0:
        return 0
    var remaining = value
    var current_max = 0
    while remaining > 0:
        var digit = remaining % 10
        if digit > current_max:
            current_max = digit
        remaining = remaining // 10
    return current_max


def min_digit(value: Int) raises -> Int:
    if value < 0:
        raise Error("min_digit: negative not supported")
    if value == 0:
        return 0
    var remaining = value
    var current_min = 9
    while remaining > 0:
        var digit = remaining % 10
        if digit < current_min:
            current_min = digit
        remaining = remaining // 10
    return current_min


def is_number_palindrome(value: Int) raises -> Bool:
    if value < 0:
        return False
    return reverse_digits_string(value) == String(value)


def add(left: Int, right: Int) -> Int:
    return left + right


def subtract(left: Int, right: Int) -> Int:
    return left - right


def multiply(left: Int, right: Int) -> Int:
    return left * right


def divide_quotient(dividend: Int, divisor: Int) -> Int:
    return dividend // divisor


def divide_remainder(dividend: Int, divisor: Int) -> Int:
    return dividend % divisor


def is_even(value: Int) -> Bool:
    return value % 2 == 0


def is_prime(value: Int) -> Bool:
    if value < 2:
        return False
    if value == 2:
        return True
    if value % 2 == 0:
        return False
    var candidate = 3
    while candidate * candidate <= value:
        if value % candidate == 0:
            return False
        candidate += 2
    return True


def factorial(value: Int) -> Int:
    var result = 1
    for factor in range(2, value + 1):
        result *= factor
    return result


def compare(left: Int, right: Int) -> Int:
    if left < right:
        return -1
    if left > right:
        return 1
    return 0
