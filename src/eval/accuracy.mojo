"""Accuracy metrics for verifiable tasks.

The training loop pairs each `VerifiableExample` with a model-produced
prediction string. This module computes scalar metrics from those
pairs — exact match, loose match, and grouped accuracy (per task type,
per language, etc.). Decoupling "produce predictions" from "score
them" keeps the eval harness reusable: any predictor (mock, baseline,
HIRPA forward pass, real-time sample) plugs in by returning a
`List[String]`.

Scope:
- `exact_match_accuracy` — strict string equality.
- `loose_match_accuracy` — whitespace trimmed + case insensitive for
  ASCII alphabetic chars. (Language-specific casing is skipped; loose
  match is mostly for English-ish tasks.)
- `GroupedAccuracy` + `accuracy_breakdown_by_key` — given a parallel
  list of group keys (e.g., task names, languages), report
  per-group accuracy.
"""

from src.data.verifiable_tasks import VerifiableExample


def _trim_ascii_whitespace(text: String) -> String:
    var bytes = text.as_bytes()
    var start = 0
    var end = len(bytes)
    while start < end:
        var value = bytes[start]
        var is_space = (
            value == UInt8(ord(" "))
            or value == UInt8(ord("\t"))
            or value == UInt8(ord("\n"))
            or value == UInt8(ord("\r"))
        )
        if not is_space:
            break
        start += 1
    while end > start:
        var value = bytes[end - 1]
        var is_space = (
            value == UInt8(ord(" "))
            or value == UInt8(ord("\t"))
            or value == UInt8(ord("\n"))
            or value == UInt8(ord("\r"))
        )
        if not is_space:
            break
        end -= 1
    var result = String("")
    for index in range(start, end):
        result += chr(Int(bytes[index]))
    return result


def _ascii_lower(text: String) -> String:
    var bytes = text.as_bytes()
    var result = String("")
    for index in range(len(bytes)):
        var value = Int(bytes[index])
        if value >= Int(ord("A")) and value <= Int(ord("Z")):
            result += chr(value + 32)
        else:
            result += chr(value)
    return result


def exact_match_accuracy(
    examples: List[VerifiableExample],
    predictions: List[String],
) raises -> Float32:
    if len(examples) != len(predictions):
        raise Error("exact_match_accuracy: examples and predictions length mismatch")
    if len(examples) == 0:
        return Float32(0.0)
    var correct = 0
    for pair_index in range(len(examples)):
        if examples[pair_index].answer == predictions[pair_index]:
            correct += 1
    return Float32(correct) / Float32(len(examples))


def loose_match_accuracy(
    examples: List[VerifiableExample],
    predictions: List[String],
) raises -> Float32:
    if len(examples) != len(predictions):
        raise Error("loose_match_accuracy: examples and predictions length mismatch")
    if len(examples) == 0:
        return Float32(0.0)
    var correct = 0
    for pair_index in range(len(examples)):
        var expected = _ascii_lower(
            _trim_ascii_whitespace(examples[pair_index].answer)
        )
        var predicted = _ascii_lower(
            _trim_ascii_whitespace(predictions[pair_index])
        )
        if expected == predicted:
            correct += 1
    return Float32(correct) / Float32(len(examples))


struct GroupAccuracy(Copyable, Movable):
    var group_key: String
    var total: Int
    var correct: Int

    def __init__(out self, var group_key: String, total: Int, correct: Int):
        self.group_key = group_key^
        self.total = total
        self.correct = correct

    def __init__(out self, *, copy: Self):
        self.group_key = String(copy.group_key)
        self.total = copy.total
        self.correct = copy.correct

    def __init__(out self, *, deinit move: Self):
        self.group_key = move.group_key^
        self.total = move.total
        self.correct = move.correct

    def fraction(self) -> Float32:
        if self.total == 0:
            return Float32(0.0)
        return Float32(self.correct) / Float32(self.total)


def accuracy_breakdown_by_key(
    examples: List[VerifiableExample],
    predictions: List[String],
    group_keys: List[String],
) raises -> List[GroupAccuracy]:
    if len(examples) != len(predictions) or len(examples) != len(group_keys):
        raise Error("accuracy_breakdown_by_key: parallel list lengths must match")
    var distinct_keys = List[String]()
    var totals = List[Int]()
    var corrects = List[Int]()
    for pair_index in range(len(examples)):
        var key = String(group_keys[pair_index])
        var found_index = -1
        for known_index in range(len(distinct_keys)):
            if distinct_keys[known_index] == key:
                found_index = known_index
        if found_index < 0:
            distinct_keys.append(key)
            totals.append(0)
            corrects.append(0)
            found_index = len(distinct_keys) - 1
        totals[found_index] = totals[found_index] + 1
        if examples[pair_index].answer == predictions[pair_index]:
            corrects[found_index] = corrects[found_index] + 1
    var results = List[GroupAccuracy]()
    for known_index in range(len(distinct_keys)):
        results.append(GroupAccuracy(
            String(distinct_keys[known_index]),
            totals[known_index],
            corrects[known_index],
        ))
    return results^
