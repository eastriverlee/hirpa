"""Pure-Mojo Parent-Infant continual learning loop core (Babble -> Recast -> Sleep).

Keeps orchestration, mission prompt formatting, teacher response parsing,
specificity and repetition verification, verified-only episodic buffering,
sleep replay mixing, ZPD difficulty adjustment, and frozen-canary promotion
gates in pure Mojo 1.3 with zero Python dependency.
"""


@fieldwise_init
struct TeacherReply(Copyable, Movable, Deinitable):
    var recast: String
    var next_stimulus: String
    var accepted: Bool
    var valid_format: Bool


@fieldwise_init
struct EpisodeRecord(Copyable, Movable, Deinitable):
    var episode_id: String
    var lang: String
    var infant_utterance: String
    var teacher_recast: String
    var teacher_next_stimulus: String
    var missing_key: String
    var verifier_source: String
    var accepted: Bool
    var surprise_score: Float32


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


def _is_allowed_source(source: String) -> Bool:
    return (
        source == "mojo_env"
        or source == "teacher_verified"
        or source == "user_correction"
    )


def _slice_bytes(text: String, start: Int, end: Int) -> String:
    var raw = text.as_bytes()
    var bounded_start = max(0, start)
    var bounded_end = min(len(raw), end)
    var output = List[UInt8]()
    for offset in range(bounded_start, bounded_end):
        output.append(raw[offset])
    return String(unsafe_from_utf8=output)


def extract_tag_content(
    response: String, open_tag: String, close_tag: String
) -> Optional[String]:
    var start_position = response.find(open_tag)
    if start_position is None:
        return None
    var content_start = start_position.value() + open_tag.byte_length()
    var remaining = _slice_bytes(response, content_start, response.byte_length())
    var end_offset = remaining.find(close_tag)
    if end_offset is None:
        return None
    return _slice_bytes(remaining, 0, end_offset.value())


def build_teacher_mission_prompt(
    lang: String,
    infant_utterance: String,
    turn_index: Int,
    difficulty_level: Int,
) -> String:
    if lang == "ko":
        return (
            "당신은 아이(HIRPA)를 키우는 교사입니다. 아첨하지 말고 현재 발화를 정직하게 평가하세요. "
            "수준="
            + String(difficulty_level)
            + "/10, 턴="
            + String(turn_index)
            + ". 아이 발화: "
            + infant_utterance
            + "\n다음 태그 형식으로만 답하세요: "
            "<recast>자연스러운 한국어 교정 표현</recast>"
            "<verdict>accepted 또는 rejected</verdict>"
            "<next>현재 수준보다 한 걸음만 어려운 다음 자극</next>"
        )
    return (
        "You are a teacher raising an infant language model (HIRPA). Do not flatter empty babble; "
        "evaluate honestly. level="
        + String(difficulty_level)
        + "/10, turn="
        + String(turn_index)
        + ". infant utterance: "
        + infant_utterance
        + "\nReply using these tags only: "
        "<recast>natural English recast</recast>"
        "<verdict>accepted or rejected</verdict>"
        "<next>next stimulus one step harder than current level</next>"
    )


def parse_teacher_turn(response: String) -> TeacherReply:
    var recast_value = extract_tag_content(response, "<recast>", "</recast>")
    var verdict_value = extract_tag_content(response, "<verdict>", "</verdict>")
    var next_value = extract_tag_content(response, "<next>", "</next>")
    if recast_value is None or verdict_value is None or next_value is None:
        return TeacherReply("", "", False, False)
    var verdict_text = verdict_value.value()
    var accepted = verdict_text == "accepted"
    var rejected = verdict_text == "rejected"
    if not accepted and not rejected:
        return TeacherReply("", "", False, False)
    return TeacherReply(
        recast_value.value(),
        next_value.value(),
        accepted,
        True,
    )


def contains_substring(haystack: String, needle: String) -> Bool:
    if needle.byte_length() == 0:
        return False
    return haystack.find(needle) is not None


def score_specificity(utterance: String, missing_key: String) -> Bool:
    return contains_substring(utterance, missing_key)


def _split_words(text: String) -> List[String]:
    var raw = text.as_bytes()
    var words = List[String]()
    var word_start = -1
    for offset in range(len(raw)):
        var byte_value = raw[offset]
        var is_space = (
            byte_value == 32 or byte_value == 9 or byte_value == 10 or byte_value == 13
        )
        if is_space:
            if word_start >= 0:
                words.append(_slice_bytes(text, word_start, offset))
                word_start = -1
        elif word_start < 0:
            word_start = offset
    if word_start >= 0:
        words.append(_slice_bytes(text, word_start, len(raw)))
    return words^


def _collect_word_bigrams(text: String) -> List[String]:
    var words = _split_words(text)
    var bigrams = List[String]()
    if len(words) < 2:
        return bigrams^
    for word_index in range(len(words) - 1):
        bigrams.append(words[word_index] + " " + words[word_index + 1])
    return bigrams^


def is_repetitive_utterance(
    candidate: String, recent_utterances: List[String], max_overlap_ratio: Float32
) -> Bool:
    var candidate_bigrams = _collect_word_bigrams(candidate)
    if len(candidate_bigrams) == 0:
        for recent_index in range(len(recent_utterances)):
            if recent_utterances[recent_index] == candidate:
                return True
        return False
    var matched_count = 0
    for bigram_index in range(len(candidate_bigrams)):
        var bigram = candidate_bigrams[bigram_index]
        for recent_index in range(len(recent_utterances)):
            if contains_substring(recent_utterances[recent_index], bigram):
                matched_count += 1
                break
    var overlap_ratio = Float32(matched_count) / Float32(len(candidate_bigrams))
    return overlap_ratio >= max_overlap_ratio


def adjust_difficulty_level(
    current_level: Int,
    recent_accept_rate: Float32,
    min_level: Int = 1,
    max_level: Int = 10,
) -> Int:
    var next_level = current_level
    if recent_accept_rate > Float32(0.70):
        next_level = current_level + 1
    elif recent_accept_rate < Float32(0.30):
        next_level = current_level - 1
    if next_level < min_level:
        return min_level
    if next_level > max_level:
        return max_level
    return next_level


def evaluate_promotion(
    baseline: CanarySnapshot, candidate: CanarySnapshot, max_drop: Float32
) -> PromotionDecision:
    if candidate.eval_ood_accuracy < baseline.eval_ood_accuracy - max_drop:
        return PromotionDecision(False, "eval_ood_accuracy")
    if candidate.proofwriter_accuracy < baseline.proofwriter_accuracy - max_drop:
        return PromotionDecision(False, "proofwriter_accuracy")
    if candidate.empty_shelf_auroc < baseline.empty_shelf_auroc - max_drop:
        return PromotionDecision(False, "empty_shelf_auroc")
    if candidate.rc_gates_mean < baseline.rc_gates_mean - max_drop:
        return PromotionDecision(False, "rc_gates_mean")
    return PromotionDecision(True, "")


struct EpisodicBuffer(Movable, Deinitable):
    var records: List[EpisodeRecord]

    def __init__(out self):
        self.records = List[EpisodeRecord]()

    def __init__(out self, *, deinit move: Self):
        self.records = move.records^

    def count(self) -> Int:
        return len(self.records)

    def _has_duplicate(self, record: EpisodeRecord) -> Bool:
        for existing_index in range(len(self.records)):
            if (
                self.records[existing_index].infant_utterance == record.infant_utterance
                and self.records[existing_index].teacher_recast == record.teacher_recast
            ):
                return True
        return False

    def try_append(mut self, var record: EpisodeRecord) -> Bool:
        if not record.accepted:
            return False
        if not _is_allowed_source(record.verifier_source):
            return False
        if self._has_duplicate(record):
            return False
        self.records.append(record^)
        return True

    def clear(mut self):
        self.records = List[EpisodeRecord]()


def compute_sleep_batch_counts(
    total_batch_size: Int, available_new: Int, new_fraction: Float32
) -> Tuple[Int, Int]:
    var desired_new = Int(Float32(total_batch_size) * new_fraction)
    if desired_new < 0:
        desired_new = 0
    if desired_new > available_new:
        desired_new = available_new
    if desired_new > total_batch_size:
        desired_new = total_batch_size
    var anchor_count = total_batch_size - desired_new
    return (desired_new, anchor_count)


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
        elif byte_value == 10:
            output.append(92)
            output.append(110)
        elif byte_value == 13:
            output.append(92)
            output.append(114)
        elif byte_value == 9:
            output.append(92)
            output.append(116)
        else:
            output.append(byte_value)
    return String(unsafe_from_utf8=output)


def format_episode_jsonl(record: EpisodeRecord) -> String:
    var accepted_text = "true" if record.accepted else "false"
    return (
        "{\"episode_id\":\""
        + _escape_json_string(record.episode_id)
        + "\",\"lang\":\""
        + _escape_json_string(record.lang)
        + "\",\"infant_utterance\":\""
        + _escape_json_string(record.infant_utterance)
        + "\",\"teacher_recast\":\""
        + _escape_json_string(record.teacher_recast)
        + "\",\"teacher_next_stimulus\":\""
        + _escape_json_string(record.teacher_next_stimulus)
        + "\",\"missing_key\":\""
        + _escape_json_string(record.missing_key)
        + "\",\"verifier_source\":\""
        + _escape_json_string(record.verifier_source)
        + "\",\"accepted\":"
        + accepted_text
        + ",\"surprise_score\":"
        + String(record.surprise_score)
        + "}"
    )
