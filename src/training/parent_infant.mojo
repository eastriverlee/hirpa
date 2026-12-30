"""Pure-Mojo Parent-Infant continual learning core (zero-ghostwriting CLS).

Implements the offline Mojo control plane for the 4-role architecture:
  - HIRPA (`slot_delta_3to1`, 268 byte+role vocab, `host=0` at eval) generates
    its own Turn 1 utterances and Turn 2 repaired answers.
  - Blind parent (`Gemma 4 E2B-it` during training) speaks only in parent
    voice inside `<parent>...</parent>` or emits `<unclear/>`.
  - Hippocampal index (`EmbeddingGemma 2`, 768-dim offline vectors) handles
    semantic deduplication and farthest-point replay selection without
    entering any reward function.
  - Deterministic `mojo_env` verifies Turn 2 communicative success and guards
    sleep promotion with NaN-safe frozen-canary rollback.
"""

from std.math import sqrt


comptime RoleAbstainTokenID = 266
comptime EpisodeClassAllPresent = "all_present"
comptime EpisodeClassUnknownWord = "unknown_word"
comptime EpisodeClassMissingCondition = "missing_condition"
comptime EpisodeClassAmbiguousTarget = "ambiguous_target"
comptime EpisodeClassConflictingObs = "conflicting_obs"
comptime EpisodeClassMissingPremise = "missing_premise"
comptime VerifierMojoEnv = "mojo_env"
comptime VerifierUserCorrection = "user_correction"


@fieldwise_init
struct ParentReply(Copyable, Movable, Deinitable):
    var text: String
    var unclear: Bool
    var valid_format: Bool


struct EpisodeRecord(Copyable, Movable, Deinitable):
    var episode_id: String
    var episode_class: String
    var lang: String
    var turn1_prompt: String
    var infant_turn1_question: String
    var missing_key: String
    var parent_turn2_reply: String
    var turn2_feedback: String
    var turn2_target: String
    var verifier_source: String
    var surprise_score: Float32
    var semantic_embedding: List[Float32]

    def __init__(
        out self,
        episode_id: String,
        episode_class: String,
        lang: String,
        turn1_prompt: String,
        infant_turn1_question: String,
        missing_key: String,
        parent_turn2_reply: String,
        turn2_feedback: String,
        turn2_target: String,
        verifier_source: String,
        surprise_score: Float32,
        var semantic_embedding: List[Float32] = List[Float32](),
    ):
        self.episode_id = episode_id
        self.episode_class = episode_class
        self.lang = lang
        self.turn1_prompt = turn1_prompt
        self.infant_turn1_question = infant_turn1_question
        self.missing_key = missing_key
        self.parent_turn2_reply = parent_turn2_reply
        self.turn2_feedback = turn2_feedback
        self.turn2_target = turn2_target
        self.verifier_source = verifier_source
        self.surprise_score = surprise_score
        self.semantic_embedding = semantic_embedding^

    def __init__(out self, *, copy: Self):
        self.episode_id = copy.episode_id
        self.episode_class = copy.episode_class
        self.lang = copy.lang
        self.turn1_prompt = copy.turn1_prompt
        self.infant_turn1_question = copy.infant_turn1_question
        self.missing_key = copy.missing_key
        self.parent_turn2_reply = copy.parent_turn2_reply
        self.turn2_feedback = copy.turn2_feedback
        self.turn2_target = copy.turn2_target
        self.verifier_source = copy.verifier_source
        self.surprise_score = copy.surprise_score
        self.semantic_embedding = copy.semantic_embedding.copy()

    def __init__(out self, *, deinit move: Self):
        self.episode_id = move.episode_id
        self.episode_class = move.episode_class
        self.lang = move.lang
        self.turn1_prompt = move.turn1_prompt
        self.infant_turn1_question = move.infant_turn1_question
        self.missing_key = move.missing_key
        self.parent_turn2_reply = move.parent_turn2_reply
        self.turn2_feedback = move.turn2_feedback
        self.turn2_target = move.turn2_target
        self.verifier_source = move.verifier_source
        self.surprise_score = move.surprise_score
        self.semantic_embedding = move.semantic_embedding^


@fieldwise_init
struct CanarySnapshot(Copyable, Movable, Deinitable):
    var eval_ood_accuracy: Float32
    var proofwriter_accuracy: Float32
    var empty_shelf_auroc: Float32
    var rc_gates_mean: Float32


@fieldwise_init
struct PromotionDecision(Copyable, Movable, Deinitable):
    var promote: Bool
    var failed_metric: String


def _is_finite(value: Float32) -> Bool:
    return value == value and (value - value) == Float32(0.0)


def _sanitize_finite(value: Float32, fallback: Float32 = Float32(0.0)) -> Float32:
    return value if _is_finite(value) else fallback


def _is_allowed_source(source: String) -> Bool:
    return source == VerifierMojoEnv or source == VerifierUserCorrection


def _is_ascii_whitespace(byte_value: UInt8) -> Bool:
    return (
        byte_value == 32 or byte_value == 9 or byte_value == 10 or byte_value == 13
    )


def _trim_whitespace(text: String) -> String:
    var raw = text.as_bytes()
    var start = 0
    var end = len(raw)
    while start < end and _is_ascii_whitespace(raw[start]):
        start += 1
    while end > start and _is_ascii_whitespace(raw[end - 1]):
        end -= 1
    var output = List[UInt8]()
    for offset in range(start, end):
        output.append(raw[offset])
    return String(unsafe_from_utf8=output)


def _neutralize_angle_brackets(text: String) -> String:
    var raw = text.as_bytes()
    var output = List[UInt8]()
    for offset in range(len(raw)):
        var byte_value = raw[offset]
        if byte_value == 60:
            output.append(91)
        elif byte_value == 62:
            output.append(93)
        else:
            output.append(byte_value)
    return String(unsafe_from_utf8=output)


def _slice_ascii_safe(text: String, start: Int, end: Int) -> String:
    var raw = text.as_bytes()
    var bounded_start = max(0, start)
    var bounded_end = min(len(raw), end)
    var output = List[UInt8]()
    for offset in range(bounded_start, bounded_end):
        output.append(raw[offset])
    return String(unsafe_from_utf8=output)


def _extract_single_tag(
    response: String, open_tag: String, close_tag: String
) -> Optional[String]:
    var start_position = response.find(open_tag)
    if start_position is None:
        return None
    var content_start = start_position.value() + open_tag.byte_length()
    var after_open = _slice_ascii_safe(
        response, content_start, response.byte_length()
    )
    if after_open.find(open_tag) is not None:
        return None
    var end_offset = after_open.find(close_tag)
    if end_offset is None:
        return None
    var after_close = _slice_ascii_safe(
        after_open, end_offset.value() + close_tag.byte_length(), after_open.byte_length()
    )
    if after_close.find(close_tag) is not None:
        return None
    return _slice_ascii_safe(after_open, 0, end_offset.value())


def build_blind_parent_prompt(
    lang: String, turn1_scene: String, infant_utterance: String
) -> String:
    var safe_utterance = _neutralize_angle_brackets(infant_utterance)
    if lang == "ko":
        return (
            "당신은 아이(HIRPA)와 대화하는 부모입니다. "
            "아이를 채점하거나 질문을 대신 고쳐 쓰지 말고, "
            "아래 상황에서 아이의 말을 듣고 부모 목소리로 자연스럽게 답하세요. "
            "도저히 무슨 말인지 알 수 없을 때만 <unclear/> 로 답하세요.\n"
            "상황: "
            + turn1_scene
            + "\n아이: "
            + safe_utterance
            + "\n응답 형식: <parent>부모의 자연스러운 한국어 대답</parent> 또는 <unclear/>"
        )
    return (
        "You are a parent talking with an infant language model (HIRPA). "
        "Do not grade the infant or rewrite its question. "
        "Respond naturally in a parent voice based on the scene and utterance. "
        "Only reply <unclear/> if the utterance is genuinely unintelligible.\n"
        "Scene: "
        + turn1_scene
        + "\nInfant: "
        + safe_utterance
        + "\nFormat: <parent>natural English parent reply</parent> or <unclear/>"
    )


def parse_parent_reply(response: String) -> ParentReply:
    var trimmed = _trim_whitespace(response)
    if trimmed == "<unclear/>" or trimmed == "<unclear></unclear>":
        return ParentReply("", True, True)
    if trimmed.find("<unclear") is not None:
        return ParentReply("", False, False)
    var content = _extract_single_tag(trimmed, "<parent>", "</parent>")
    if content is None:
        return ParentReply("", False, False)
    var reply_text = _trim_whitespace(content.value())
    if reply_text.byte_length() == 0:
        return ParentReply("", False, False)
    return ParentReply(reply_text, False, True)


def verify_communicative_success(
    episode_class: String, emitted_abstain: Bool, turn2_exact_match: Bool
) -> Bool:
    if episode_class == EpisodeClassAllPresent:
        return (not emitted_abstain) and turn2_exact_match
    return emitted_abstain and turn2_exact_match


def cosine_similarity(
    left: List[Float32], right: List[Float32]
) raises -> Float32:
    if len(left) != len(right):
        raise Error("cosine_similarity: embedding dimensions must match")
    if len(left) == 0:
        return Float32(0.0)
    var dot_product: Float32 = 0.0
    var left_norm_squared: Float32 = 0.0
    var right_norm_squared: Float32 = 0.0
    for index in range(len(left)):
        var left_value = left[index]
        var right_value = right[index]
        if not _is_finite(left_value) or not _is_finite(right_value):
            return Float32(0.0)
        dot_product += left_value * right_value
        left_norm_squared += left_value * left_value
        right_norm_squared += right_value * right_value
    if left_norm_squared <= Float32(0.0) or right_norm_squared <= Float32(0.0):
        return Float32(0.0)
    return dot_product / (sqrt(left_norm_squared) * sqrt(right_norm_squared))


def adjust_difficulty_level(
    current_level: Int,
    recent_accept_rate: Float32,
    turns_at_level: Int = 1,
    min_turns_before_change: Int = 1,
    min_level: Int = 1,
    max_level: Int = 10,
) raises -> Int:
    if min_level > max_level:
        raise Error("adjust_difficulty_level: min_level must be <= max_level")
    var clamped_level = current_level
    if clamped_level < min_level:
        clamped_level = min_level
    elif clamped_level > max_level:
        clamped_level = max_level
    if turns_at_level < min_turns_before_change or not _is_finite(
        recent_accept_rate
    ):
        return clamped_level
    if recent_accept_rate > Float32(0.70) and clamped_level < max_level:
        return clamped_level + 1
    if recent_accept_rate < Float32(0.30) and clamped_level > min_level:
        return clamped_level - 1
    return clamped_level


def evaluate_promotion(
    baseline: CanarySnapshot, candidate: CanarySnapshot, max_drop: Float32
) -> PromotionDecision:
    if not _is_finite(max_drop) or max_drop < Float32(0.0):
        return PromotionDecision(False, "invalid_max_drop")
    if not (candidate.eval_ood_accuracy >= baseline.eval_ood_accuracy - max_drop):
        return PromotionDecision(False, "eval_ood_accuracy")
    if not (
        candidate.proofwriter_accuracy >= baseline.proofwriter_accuracy - max_drop
    ):
        return PromotionDecision(False, "proofwriter_accuracy")
    if not (candidate.empty_shelf_auroc >= baseline.empty_shelf_auroc - max_drop):
        return PromotionDecision(False, "empty_shelf_auroc")
    if not (candidate.rc_gates_mean >= baseline.rc_gates_mean - max_drop):
        return PromotionDecision(False, "rc_gates_mean")
    return PromotionDecision(True, "")


struct EpisodicBuffer(Movable, Deinitable):
    var records: List[EpisodeRecord]
    var max_capacity: Int
    var hard_example_tail_count: Int
    var duplicate_similarity_threshold: Float32

    def __init__(
        out self,
        max_capacity: Int = 4096,
        hard_example_tail_count: Int = 64,
        duplicate_similarity_threshold: Float32 = Float32(0.92),
    ):
        self.records = List[EpisodeRecord]()
        self.max_capacity = max(1, max_capacity)
        self.hard_example_tail_count = max(0, hard_example_tail_count)
        self.duplicate_similarity_threshold = duplicate_similarity_threshold

    def __init__(out self, *, deinit move: Self):
        self.records = move.records^
        self.max_capacity = move.max_capacity
        self.hard_example_tail_count = move.hard_example_tail_count
        self.duplicate_similarity_threshold = move.duplicate_similarity_threshold

    def count(self) -> Int:
        return len(self.records)

    def _is_duplicate(self, record: EpisodeRecord) raises -> Bool:
        for existing_index in range(len(self.records)):
            var existing = self.records[existing_index].copy()
            if (
                existing.lang == record.lang
                and existing.episode_class == record.episode_class
                and existing.missing_key == record.missing_key
                and existing.infant_turn1_question
                == record.infant_turn1_question
            ):
                return True
            if (
                len(record.semantic_embedding) > 0
                and len(existing.semantic_embedding)
                == len(record.semantic_embedding)
            ):
                var similarity = cosine_similarity(
                    existing.semantic_embedding, record.semantic_embedding
                )
                if similarity >= self.duplicate_similarity_threshold:
                    return True
        return False

    def _evict_lowest_surprise(mut self):
        if len(self.records) == 0:
            return
        var lowest_index = 0
        var lowest_score = self.records[0].surprise_score
        for index in range(1, len(self.records)):
            if self.records[index].surprise_score < lowest_score:
                lowest_score = self.records[index].surprise_score
                lowest_index = index
        _ = self.records.pop(lowest_index)

    def try_append(mut self, var record: EpisodeRecord) raises -> Bool:
        if record.episode_id.byte_length() == 0:
            return False
        if record.episode_class.byte_length() == 0:
            return False
        if not _is_allowed_source(record.verifier_source):
            return False
        if not _is_finite(record.surprise_score):
            return False
        if self._is_duplicate(record):
            return False
        if len(self.records) >= self.max_capacity:
            self._evict_lowest_surprise()
        self.records.append(record^)
        return True

    def select_diverse_indices(self, target_count: Int) raises -> List[Int]:
        var total = len(self.records)
        var selected = List[Int]()
        if target_count <= 0 or total == 0:
            return selected^
        var limit = min(target_count, total)
        var chosen = List[Bool]()
        for _ in range(total):
            chosen.append(False)

        var seed_index = 0
        var highest_surprise = self.records[0].surprise_score
        for index in range(1, total):
            if self.records[index].surprise_score > highest_surprise:
                highest_surprise = self.records[index].surprise_score
                seed_index = index
        chosen[seed_index] = True
        selected.append(seed_index)

        while len(selected) < limit:
            var best_index = -1
            var best_distance = Float32(-1.0)
            for candidate_index in range(total):
                if chosen[candidate_index]:
                    continue
                var candidate_embedding = self.records[
                    candidate_index
                ].semantic_embedding.copy()
                if len(candidate_embedding) == 0:
                    if best_distance < Float32(0.0):
                        best_distance = Float32(0.0)
                        best_index = candidate_index
                    continue
                var nearest_similarity = Float32(-1.0)
                for picked_pos in range(len(selected)):
                    var picked_embedding = self.records[
                        selected[picked_pos]
                    ].semantic_embedding.copy()
                    if len(picked_embedding) != len(candidate_embedding):
                        continue
                    var similarity = cosine_similarity(
                        candidate_embedding, picked_embedding
                    )
                    if similarity > nearest_similarity:
                        nearest_similarity = similarity
                var min_distance = Float32(1.0) - nearest_similarity
                if min_distance > best_distance:
                    best_distance = min_distance
                    best_index = candidate_index
            if best_index < 0:
                break
            chosen[best_index] = True
            selected.append(best_index)
        return selected^

    def rotate_after_sleep(mut self):
        var keep_count = min(self.hard_example_tail_count, len(self.records))
        var kept = List[EpisodeRecord]()
        var used = List[Bool]()
        for _ in range(len(self.records)):
            used.append(False)
        for _ in range(keep_count):
            var best_index = -1
            var best_score = Float32(-1e30)
            for index in range(len(self.records)):
                if used[index]:
                    continue
                if self.records[index].surprise_score > best_score:
                    best_score = self.records[index].surprise_score
                    best_index = index
            if best_index < 0:
                break
            used[best_index] = True
            kept.append(self.records[best_index].copy())
        self.records = kept^


def compute_sleep_batch_counts(
    total_batch_size: Int, available_new: Int, new_fraction: Float32
) -> Tuple[Int, Int]:
    if total_batch_size <= 0:
        return (0, 0)
    var bounded_available = max(0, available_new)
    var bounded_fraction = _sanitize_finite(new_fraction, Float32(0.0))
    if bounded_fraction < Float32(0.0):
        bounded_fraction = Float32(0.0)
    elif bounded_fraction > Float32(1.0):
        bounded_fraction = Float32(1.0)
    var desired_new = Int(Float32(total_batch_size) * bounded_fraction)
    var selected_new = min(desired_new, min(bounded_available, total_batch_size))
    return (selected_new, total_batch_size - selected_new)


def _hex_digit(value: Int) -> UInt8:
    if value < 10:
        return UInt8(48 + value)
    return UInt8(97 + (value - 10))


def _escape_json_string(value: String) -> String:
    var raw = value.as_bytes()
    var output = List[UInt8]()
    for offset in range(len(raw)):
        var byte_value = raw[offset]
        if byte_value == 34:
            output.append(92)
            output.append(34)
        elif byte_value == 92:
            output.append(92)
            output.append(92)
        elif byte_value == 8:
            output.append(92)
            output.append(98)
        elif byte_value == 12:
            output.append(92)
            output.append(102)
        elif byte_value == 10:
            output.append(92)
            output.append(110)
        elif byte_value == 13:
            output.append(92)
            output.append(114)
        elif byte_value == 9:
            output.append(92)
            output.append(116)
        elif byte_value < 32:
            var integer_value = Int(byte_value)
            output.append(92)
            output.append(117)
            output.append(48)
            output.append(48)
            output.append(_hex_digit((integer_value >> 4) & 0xF))
            output.append(_hex_digit(integer_value & 0xF))
        else:
            output.append(byte_value)
    return String(unsafe_from_utf8=output)


def format_episode_jsonl(record: EpisodeRecord) -> String:
    var safe_surprise = _sanitize_finite(record.surprise_score, Float32(0.0))
    return (
        "{\"episode_id\":\""
        + _escape_json_string(record.episode_id)
        + "\",\"class\":\""
        + _escape_json_string(record.episode_class)
        + "\",\"lang\":\""
        + _escape_json_string(record.lang)
        + "\",\"turn1_prompt\":\""
        + _escape_json_string(record.turn1_prompt)
        + "\",\"infant_turn1_question\":\""
        + _escape_json_string(record.infant_turn1_question)
        + "\",\"missing_key\":\""
        + _escape_json_string(record.missing_key)
        + "\",\"parent_turn2_reply\":\""
        + _escape_json_string(record.parent_turn2_reply)
        + "\",\"turn2_feedback\":\""
        + _escape_json_string(record.turn2_feedback)
        + "\",\"turn2_target\":\""
        + _escape_json_string(record.turn2_target)
        + "\",\"verifier_source\":\""
        + _escape_json_string(record.verifier_source)
        + "\",\"surprise_score\":"
        + String(safe_surprise)
        + "}"
    )
