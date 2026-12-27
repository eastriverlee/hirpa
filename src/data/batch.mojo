"""Tokenized batch construction — bridges generators and model input.

Converts `VerifiableExample` text pairs into the token-ID sequences the
model consumes, using `GraphemeTokenizer` under the §3.4 vocabulary
layout. The pipeline scans all generated text into the tokenizer's
vocab before encoding — this keeps the vocab aligned with whatever
codepoints actually appear in the batch, which matters once
multilingual generators land (Korean jamo, CJK, Devanagari). For
ASCII-only corpora the scan is a no-op: codepoints < 128 use identity
mapping and don't need registration.
"""

from src.data.tokenizer import GraphemeTokenizer
from src.data.verifiable_tasks import (
    VerifiableExample,
    generate_random_example,
)


struct TokenizedExample(Copyable, Movable):
    var question_token_ids: List[Int]
    var answer_token_ids: List[Int]

    def __init__(
        out self,
        var question_token_ids: List[Int],
        var answer_token_ids: List[Int],
    ):
        self.question_token_ids = question_token_ids^
        self.answer_token_ids = answer_token_ids^


def tokenize_verifiable_example(
    tokenizer: GraphemeTokenizer,
    example: VerifiableExample,
) raises -> TokenizedExample:
    var question_token_ids = List[Int]()
    tokenizer.encode(example.question, question_token_ids)
    var answer_token_ids = List[Int]()
    tokenizer.encode(example.answer, answer_token_ids)
    return TokenizedExample(question_token_ids^, answer_token_ids^)


def register_example_codepoints(
    mut tokenizer: GraphemeTokenizer,
    example: VerifiableExample,
) raises:
    tokenizer.build_from_text(example.question)
    tokenizer.build_from_text(example.answer)


def build_tokenized_batch(
    mut tokenizer: GraphemeTokenizer,
    word_bank: List[String],
    example_count: Int,
) raises -> List[TokenizedExample]:
    var examples = List[VerifiableExample]()
    for _ in range(example_count):
        examples.append(generate_random_example(word_bank))

    for example_index in range(example_count):
        register_example_codepoints(tokenizer, examples[example_index])

    var batch = List[TokenizedExample]()
    for example_index in range(example_count):
        batch.append(
            tokenize_verifiable_example(tokenizer, examples[example_index])
        )
    return batch^
