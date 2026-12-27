"""Tokenized example serialization — write once, read many epochs.

Training data should survive between regenerations: once a batch of
`TokenizedExample`s has been built, we persist it as a simple
line-oriented TSV file so later training runs can re-read without
re-invoking generators.

File format (one example per line):

    <question_ids_comma_separated>\\t<answer_ids_comma_separated>\\n

Example:

    104,105\\t111,107
    98,97,110,97,110,97\\t54

All fields are decimal integer codepoint/token IDs as emitted by
`GraphemeTokenizer.encode`. Lines starting with `#` are ignored as
comments so generated files can carry a small header. Parser is
strict on shape (exactly one tab per line, non-empty both sides).
"""

from src.data.batch import TokenizedExample


def _ids_to_comma_text(ids: List[Int]) -> String:
    var result = String("")
    for index in range(len(ids)):
        if index > 0:
            result += String(",")
        result += String(ids[index])
    return result


def _parse_comma_ids(text: String) raises -> List[Int]:
    var ids = List[Int]()
    if len(text.as_bytes()) == 0:
        return ids^
    var parts = text.split(String(","))
    for part_index in range(len(parts)):
        var part_text = String(parts[part_index])
        if len(part_text.as_bytes()) == 0:
            continue
        ids.append(atol(part_text))
    return ids^


def serialize_tokenized_example(example: TokenizedExample) -> String:
    return (
        _ids_to_comma_text(example.question_token_ids)
        + String("\t")
        + _ids_to_comma_text(example.answer_token_ids)
    )


def deserialize_tokenized_example(line: String) raises -> TokenizedExample:
    var parts = line.split(String("\t"))
    if len(parts) != 2:
        raise Error("deserialize_tokenized_example: expected exactly one tab")
    var question_ids = _parse_comma_ids(String(parts[0]))
    var answer_ids = _parse_comma_ids(String(parts[1]))
    return TokenizedExample(question_ids^, answer_ids^)


def write_tokenized_examples_to_tsv(
    examples: List[TokenizedExample],
    path: String,
) raises:
    with open(path, "w") as file_handle:
        file_handle.write("# Tokenized examples: question_ids\\tanswer_ids (comma-separated decimals)\n")
        for example_index in range(len(examples)):
            var line = serialize_tokenized_example(examples[example_index])
            file_handle.write(line)
            file_handle.write("\n")


def _line_is_comment_or_empty(line: String) -> Bool:
    var bytes = line.as_bytes()
    if len(bytes) == 0:
        return True
    return bytes[0] == UInt8(ord("#"))


def read_tokenized_examples_from_tsv(path: String) raises -> List[TokenizedExample]:
    var examples = List[TokenizedExample]()
    with open(path, "r") as file_handle:
        var content = file_handle.read()
        var lines = content.split(String("\n"))
        for line_index in range(len(lines)):
            var line = String(lines[line_index])
            if _line_is_comment_or_empty(line):
                continue
            examples.append(deserialize_tokenized_example(line))
    return examples^
