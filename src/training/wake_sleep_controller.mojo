"""Pure-Mojo wake-sleep file-seam controller for the 4-role CLS loop.

Owns replay export, post-sleep canary parsing, NaN-safe promotion/rollback
decisions, ZPD difficulty stepping, and EpisodicBuffer rotation. Python only
runs the Sleep backward step and writes `candidate_canary.json`.
"""

from src.training.parent_infant import (
    CanarySnapshot,
    EpisodicBuffer,
    PromotionDecision,
    adjust_difficulty_level,
    compute_sleep_batch_counts,
    evaluate_promotion,
    format_episode_jsonl,
)


@fieldwise_init
struct SleepExportSummary(Copyable, Movable, Deinitable):
    var exported_new_count: Int
    var anchor_target_count: Int
    var output_path: String


@fieldwise_init
struct SleepCommitSummary(Copyable, Movable, Deinitable):
    var promoted: Bool
    var failed_metric: String
    var remaining_buffer_count: Int
    var next_difficulty_level: Int
    var decision_path: String


def _is_whitespace_byte(byte_value: UInt8) -> Bool:
    return (
        byte_value == 32 or byte_value == 9 or byte_value == 10 or byte_value == 13
    )


def _is_value_terminator(byte_value: UInt8) -> Bool:
    return (
        _is_whitespace_byte(byte_value)
        or byte_value == 44
        or byte_value == 125
        or byte_value == 93
    )


def _slice_bytes_range(text: String, start: Int, end: Int) -> String:
    var raw = text.as_bytes()
    var bounded_start = max(0, start)
    var bounded_end = min(len(raw), end)
    var output = List[UInt8]()
    for offset in range(bounded_start, bounded_end):
        output.append(raw[offset])
    return String(unsafe_from_utf8=output)


def _extract_raw_json_value(json_text: String, key: String) -> Optional[String]:
    var pattern = "\"" + key + "\""
    var key_pos = json_text.find(pattern)
    if key_pos is None:
        return None
    var raw = json_text.as_bytes()
    var total = len(raw)
    var cursor = key_pos.value() + pattern.byte_length()
    while cursor < total and _is_whitespace_byte(raw[cursor]):
        cursor += 1
    if cursor >= total or raw[cursor] != 58:
        return None
    cursor += 1
    while cursor < total and _is_whitespace_byte(raw[cursor]):
        cursor += 1
    if cursor >= total:
        return None
    var value_start = cursor
    while cursor < total and not _is_value_terminator(raw[cursor]):
        cursor += 1
    return _slice_bytes_range(json_text, value_start, cursor)


def _parse_float32_or_nan(token: String) -> Float32:
    var nan_value = Float32(0.0) / Float32(0.0)
    var raw = token.as_bytes()
    var total = len(raw)
    if total == 0:
        return nan_value
    if token == "null" or token == "\"nan\"" or token == "\"NaN\"" or token == "NaN" or token == "nan":
        return nan_value
    if token == "\"inf\"" or token == "\"-inf\"" or token == "Infinity" or token == "-Infinity":
        return nan_value

    var cursor = 0
    var negative = False
    if raw[cursor] == 45:
        negative = True
        cursor += 1
    elif raw[cursor] == 43:
        cursor += 1
    if cursor >= total:
        return nan_value

    var integer_part: Float64 = 0.0
    var digit_count = 0
    while cursor < total and raw[cursor] >= 48 and raw[cursor] <= 57:
        integer_part = integer_part * 10.0 + Float64(Int(raw[cursor]) - 48)
        cursor += 1
        digit_count += 1

    var fraction_part: Float64 = 0.0
    var fraction_scale: Float64 = 1.0
    if cursor < total and raw[cursor] == 46:
        cursor += 1
        while cursor < total and raw[cursor] >= 48 and raw[cursor] <= 57:
            fraction_part = fraction_part * 10.0 + Float64(Int(raw[cursor]) - 48)
            fraction_scale *= 10.0
            cursor += 1
            digit_count += 1

    if digit_count == 0:
        return nan_value

    var value = integer_part + fraction_part / fraction_scale
    if cursor < total and (raw[cursor] == 101 or raw[cursor] == 69):
        cursor += 1
        var exp_negative = False
        if cursor < total and raw[cursor] == 45:
            exp_negative = True
            cursor += 1
        elif cursor < total and raw[cursor] == 43:
            cursor += 1
        var exponent = 0
        var exp_digits = 0
        while cursor < total and raw[cursor] >= 48 and raw[cursor] <= 57:
            exponent = exponent * 10 + (Int(raw[cursor]) - 48)
            cursor += 1
            exp_digits += 1
        if exp_digits == 0:
            return nan_value
        var factor: Float64 = 1.0
        for _ in range(exponent):
            factor *= 10.0
        value = value / factor if exp_negative else value * factor

    if cursor != total:
        return nan_value
    return Float32(-value if negative else value)


def _extract_metric_or_nan(json_text: String, key: String) -> Float32:
    var raw_value = _extract_raw_json_value(json_text, key)
    if raw_value is None:
        return Float32(0.0) / Float32(0.0)
    return _parse_float32_or_nan(raw_value.value())


def parse_canary_snapshot_json(json_text: String) -> CanarySnapshot:
    return CanarySnapshot(
        _extract_metric_or_nan(json_text, "eval_ood_accuracy"),
        _extract_metric_or_nan(json_text, "proofwriter_accuracy"),
        _extract_metric_or_nan(json_text, "empty_shelf_auroc"),
        _extract_metric_or_nan(json_text, "rc_gates_mean"),
    )


def read_canary_snapshot(path: String) raises -> CanarySnapshot:
    with open(path, "r") as file_handle:
        var content = file_handle.read()
        return parse_canary_snapshot_json(content)


def export_sleep_batch(
    buffer: EpisodicBuffer,
    total_batch_size: Int,
    new_fraction: Float32,
    output_path: String,
) raises -> SleepExportSummary:
    var counts = compute_sleep_batch_counts(
        total_batch_size, buffer.count(), new_fraction
    )
    var selected_indices = buffer.select_diverse_indices(counts[0])
    with open(output_path, "w") as file_handle:
        for index in range(len(selected_indices)):
            var record_index = selected_indices[index]
            file_handle.write(format_episode_jsonl(buffer.records[record_index]))
            file_handle.write(String("\n"))
    return SleepExportSummary(len(selected_indices), counts[1], output_path)


def format_promotion_decision_json(
    decision: PromotionDecision, ema_tau: Float32, next_difficulty_level: Int
) -> String:
    var promote_text = "true" if decision.promote else "false"
    var safe_tau = ema_tau if (ema_tau == ema_tau and ema_tau >= Float32(0.0) and ema_tau <= Float32(1.0)) else Float32(0.0)
    return (
        "{\"promote\":"
        + promote_text
        + ",\"failed_metric\":\""
        + decision.failed_metric
        + "\",\"ema_tau\":"
        + String(safe_tau)
        + ",\"next_difficulty_level\":"
        + String(next_difficulty_level)
        + "}\n"
    )


def finalize_sleep_cycle(
    mut buffer: EpisodicBuffer,
    baseline: CanarySnapshot,
    candidate_canary_path: String,
    decision_output_path: String,
    max_drop: Float32,
    ema_tau: Float32,
    current_level: Int,
    recent_accept_rate: Float32,
    turns_at_level: Int = 1,
    min_turns_before_change: Int = 1,
) raises -> SleepCommitSummary:
    var candidate = read_canary_snapshot(candidate_canary_path)
    var decision = evaluate_promotion(baseline, candidate, max_drop)
    var next_level = current_level
    if decision.promote:
        buffer.rotate_after_sleep()
        next_level = adjust_difficulty_level(
            current_level,
            recent_accept_rate,
            turns_at_level,
            min_turns_before_change,
        )
    with open(decision_output_path, "w") as file_handle:
        file_handle.write(
            format_promotion_decision_json(decision, ema_tau, next_level)
        )
    return SleepCommitSummary(
        decision.promote,
        decision.failed_metric,
        buffer.count(),
        next_level,
        decision_output_path,
    )
