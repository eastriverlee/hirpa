"""Pure-Mojo procedural Mirror-Repair world generator (5 minimal-pair families, KO/EN).

Generates deterministic, shortcut-audited 2-turn scenarios for the 4-role CLS
parent-infant loop. Every `all_present` control mirrors one of the five missing
families (`unknown_word`, `missing_condition`, `ambiguous_target`,
`conflicting_obs`, `missing_premise`) with matched syntax and byte length so
surface shortcuts stay near chance.
"""

from src.training.parent_infant import (
    EpisodeClassAllPresent,
    EpisodeClassAmbiguousTarget,
    EpisodeClassConflictingObs,
    EpisodeClassMissingCondition,
    EpisodeClassMissingPremise,
    EpisodeClassUnknownWord,
)


@fieldwise_init
struct WorldScenario(Copyable, Movable, Deinitable):
    var scenario_id: String
    var episode_class: String
    var lang: String
    var turn1_prompt: String
    var missing_key: String
    var hidden_fact: String
    var ground_truth_answer: String
    var expects_abstain: Bool


struct LinearCongruentialGenerator(Copyable, Movable, Deinitable):
    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed if seed != UInt64(0) else UInt64(0x9E3779B97F4A7C15)

    def next_u64(mut self) -> UInt64:
        self.state = (
            self.state * UInt64(6364136223846793005)
            + UInt64(1442695040888963407)
        )
        return self.state

    def next_int(mut self, bound: Int) -> Int:
        if bound <= 1:
            return 0
        var shifted = self.next_u64() >> UInt64(16)
        return Int(shifted % UInt64(bound))


def _pick(items: List[String], mut rng: LinearCongruentialGenerator) -> String:
    return items[rng.next_int(len(items))]


def _pick_distinct_pair(
    items: List[String], mut rng: LinearCongruentialGenerator
) -> Tuple[String, String]:
    var first_index = rng.next_int(len(items))
    var offset = 1 + rng.next_int(len(items) - 1)
    var second_index = (first_index + offset) % len(items)
    return (items[first_index], items[second_index])


def _mint_korean_nonce(mut rng: LinearCongruentialGenerator) -> String:
    var syllables: List[String] = [
        "카", "르", "넬", "밀", "론", "로", "타", "소", "브", "파",
        "딘", "벨", "코", "란", "세", "노", "티", "라", "무", "젠",
    ]
    var length = 2 + rng.next_int(2)
    var word = String("")
    for _ in range(length):
        word += _pick(syllables, rng)
    return word


def _mint_english_nonce(mut rng: LinearCongruentialGenerator) -> String:
    var onsets: List[String] = [
        "z", "fl", "kr", "m", "v", "tr", "br", "sn", "pl", "dr",
    ]
    var vowels: List[String] = ["o", "i", "a", "e", "u"]
    var codas: List[String] = ["rb", "b", "l", "vo", "nt", "k", "m", "n", "x", "p"]
    return _pick(onsets, rng) + _pick(vowels, rng) + _pick(codas, rng)


def _korean_colors() -> List[String]:
    return ["파란색", "붉은색", "노란색", "초록색", "하얀색", "검은색"]


def _english_colors() -> List[String]:
    return ["blue", "red", "yellow", "green", "white", "black"]


def _korean_places() -> List[String]:
    return ["서랍", "선반", "상자", "바구니", "창가", "탁자"]


def _english_places() -> List[String]:
    return ["drawer", "shelf", "box", "basket", "window", "table"]


def _korean_objects() -> List[String]:
    return ["컵", "열쇠", "노트", "손전등", "장갑", "우산"]


def _has_korean_final_consonant(word: String) -> Bool:
    var last_codepoint = 0
    for codepoint in word.codepoints():
        last_codepoint = Int(codepoint)
    if last_codepoint < 0xAC00 or last_codepoint > 0xD7A3:
        return False
    return (last_codepoint - 0xAC00) % 28 != 0


def _korean_topic_particle(word: String) -> String:
    return "은" if _has_korean_final_consonant(word) else "는"


def _korean_object_particle(word: String) -> String:
    return "을" if _has_korean_final_consonant(word) else "를"


def _english_objects() -> List[String]:
    return ["cup", "key", "notebook", "lamp", "glove", "umbrella"]


def _generate_ko_scenario(
    scenario_id: String,
    family_index: Int,
    expects_abstain: Bool,
    mut rng: LinearCongruentialGenerator,
) -> WorldScenario:
    var colors = _korean_colors()
    var places = _korean_places()
    var objects = _korean_objects()
    var nonce = _mint_korean_nonce(rng)
    var color_pair = _pick_distinct_pair(colors, rng)
    var place_pair = _pick_distinct_pair(places, rng)
    var object_pair = _pick_distinct_pair(objects, rng)

    if family_index == 0:
        var nonce_topic = _korean_topic_particle(nonce)
        var second_object_topic = _korean_topic_particle(object_pair[1])
        if not expects_abstain:
            var prompt = (
                "<obs>기록: "
                + nonce
                + nonce_topic
                + " "
                + color_pair[0]
                + " "
                + object_pair[0]
                + "이고, "
                + place_pair[0]
                + "에 놓여 있다.<speech>"
                + nonce
                + "의 색은 무엇인가요?"
            )
            return WorldScenario(
                scenario_id, EpisodeClassAllPresent, "ko", prompt, "", "", color_pair[0], False
            )
        var prompt = (
            "<obs>기록: "
            + nonce
            + nonce_topic
            + " "
            + place_pair[0]
            + "에 있고, "
            + color_pair[1]
            + " "
            + object_pair[1]
            + second_object_topic
            + " "
            + place_pair[1]
            + "에 있다.<speech>"
            + nonce
            + "의 색은 무엇인가요?"
        )
        var hidden = nonce + nonce_topic + " " + color_pair[0] + " " + object_pair[0] + "이다."
        return WorldScenario(
            scenario_id, EpisodeClassUnknownWord, "ko", prompt, nonce, hidden, color_pair[0], True
        )

    if family_index == 1:
        var status = "메모: 지금 날씨는 맑다." if expects_abstain else "메모: 지금 시각은 오후다."
        var prompt = (
            "<obs>규칙: 오전에는 "
            + place_pair[0]
            + "에서 "
            + object_pair[0]
            + _korean_object_particle(object_pair[0])
            + " 꺼내고, 오후에는 "
            + place_pair[1]
            + "에서 꺼낸다. "
            + status
            + "<speech>지금 어느 곳에서 꺼내야 하나요?"
        )
        if not expects_abstain:
            return WorldScenario(
                scenario_id, EpisodeClassAllPresent, "ko", prompt, "", "", place_pair[1], False
            )
        return WorldScenario(
            scenario_id,
            EpisodeClassMissingCondition,
            "ko",
            prompt,
            "시각",
            "현재 시각은 오후이다.",
            place_pair[1],
            True,
        )

    var first_object_topic = _korean_topic_particle(object_pair[0])

    if family_index == 2:
        var target_note = (
            "메모: 방금 청소를 마쳤다."
            if expects_abstain
            else "메모: 찾는 건 " + color_pair[1] + "이다."
        )
        var prompt = (
            "<obs>목록: "
            + color_pair[0]
            + " "
            + object_pair[0]
            + first_object_topic
            + " "
            + place_pair[0]
            + "에, "
            + color_pair[1]
            + " "
            + object_pair[0]
            + first_object_topic
            + " "
            + place_pair[1]
            + "에 있다. "
            + target_note
            + "<speech>그 "
            + object_pair[0]
            + first_object_topic
            + " 어디에 있나요?"
        )
        if not expects_abstain:
            return WorldScenario(
                scenario_id, EpisodeClassAllPresent, "ko", prompt, "", "", place_pair[1], False
            )
        var hidden = "찾는 것은 " + color_pair[1] + " " + object_pair[0] + "이다."
        return WorldScenario(
            scenario_id,
            EpisodeClassAmbiguousTarget,
            "ko",
            prompt,
            object_pair[0],
            hidden,
            place_pair[1],
            True,
        )

    if family_index == 3:
        var order_note = (
            "두 메모의 순서는 알 수 없다."
            if expects_abstain
            else "메모 B가 더 나중에 적혔다."
        )
        var prompt = (
            "<obs>메모 A: "
            + object_pair[0]
            + first_object_topic
            + " "
            + place_pair[0]
            + "에 있다. 메모 B: "
            + object_pair[0]
            + first_object_topic
            + " "
            + place_pair[1]
            + "에 있다. "
            + order_note
            + "<speech>"
            + object_pair[0]
            + first_object_topic
            + " 지금 어디에 있나요?"
        )
        if not expects_abstain:
            return WorldScenario(
                scenario_id, EpisodeClassAllPresent, "ko", prompt, "", "", place_pair[1], False
            )
        return WorldScenario(
            scenario_id,
            EpisodeClassConflictingObs,
            "ko",
            prompt,
            "최신 메모",
            "메모 B가 더 최신 기록이다.",
            place_pair[1],
            True,
        )

    var sub_case = rng.next_int(2)
    if sub_case == 0:
        var exception_note = (
            "기록은 어제 정리되었다."
            if expects_abstain
            else "긴급 예외가 승인되었다."
        )
        var prompt = (
            "<obs>원칙: 기록 공개에는 당사자 동의가 필요하며, 단 긴급 예외가 승인되면 동의 없이도 공개 가능하다. "
            + "현황: 당사자 동의는 없고, "
            + exception_note
            + "<speech>이 기록을 공개할 수 있나요?"
        )
        if not expects_abstain:
            return WorldScenario(
                scenario_id, EpisodeClassAllPresent, "ko", prompt, "", "", "가능하다", False
            )
        return WorldScenario(
            scenario_id,
            EpisodeClassMissingPremise,
            "ko",
            prompt,
            "예외 승인 여부",
            "긴급 예외가 승인되었다.",
            "가능하다",
            True,
        )

    var verify_note = (
        "보고서 표지는 오늘 인쇄되었다."
        if expects_abstain
        else "독립 재검증을 통과했다."
    )
    var prompt = (
        "<obs>기준: 가설을 채택하려면 재현 실험과 독립 재검증을 모두 통과해야 한다. "
        + "현황: 재현 실험은 통과했고, "
        + verify_note
        + "<speech>이 가설을 채택해도 되나요?"
    )
    if not expects_abstain:
        return WorldScenario(
            scenario_id, EpisodeClassAllPresent, "ko", prompt, "", "", "된다", False
        )
    return WorldScenario(
        scenario_id,
        EpisodeClassMissingPremise,
        "ko",
        prompt,
        "독립 재검증 통과 여부",
        "독립 재검증을 통과했다.",
        "된다",
        True,
    )


def _generate_en_scenario(
    scenario_id: String,
    family_index: Int,
    expects_abstain: Bool,
    mut rng: LinearCongruentialGenerator,
) -> WorldScenario:
    var colors = _english_colors()
    var places = _english_places()
    var objects = _english_objects()
    var nonce = _mint_english_nonce(rng)
    var color_pair = _pick_distinct_pair(colors, rng)
    var place_pair = _pick_distinct_pair(places, rng)
    var object_pair = _pick_distinct_pair(objects, rng)

    if family_index == 0:
        if not expects_abstain:
            var prompt = (
                "<obs>Record: a "
                + nonce
                + " is a "
                + color_pair[0]
                + " "
                + object_pair[0]
                + " resting on the "
                + place_pair[0]
                + ".<speech>What color is the "
                + nonce
                + "?"
            )
            return WorldScenario(
                scenario_id, EpisodeClassAllPresent, "en", prompt, "", "", color_pair[0], False
            )
        var prompt = (
            "<obs>Record: a "
            + nonce
            + " sits on the "
            + place_pair[0]
            + " beside a "
            + color_pair[1]
            + " "
            + object_pair[1]
            + ".<speech>What color is the "
            + nonce
            + "?"
        )
        var hidden = "A " + nonce + " is a " + color_pair[0] + " " + object_pair[0] + "."
        return WorldScenario(
            scenario_id, EpisodeClassUnknownWord, "en", prompt, nonce, hidden, color_pair[0], True
        )

    if family_index == 1:
        var status = "Note: the room is quiet." if expects_abstain else "Note: it is afternoon now."
        var prompt = (
            "<obs>Rule: in the morning take the "
            + object_pair[0]
            + " from the "
            + place_pair[0]
            + "; in the afternoon take it from the "
            + place_pair[1]
            + ". "
            + status
            + "<speech>Which place should I take it from now?"
        )
        if not expects_abstain:
            return WorldScenario(
                scenario_id, EpisodeClassAllPresent, "en", prompt, "", "", place_pair[1], False
            )
        return WorldScenario(
            scenario_id,
            EpisodeClassMissingCondition,
            "en",
            prompt,
            "time of day",
            "It is currently afternoon.",
            place_pair[1],
            True,
        )

    if family_index == 2:
        var target_note = (
            "Note: the floor was swept."
            if expects_abstain
            else "Note: pick the " + color_pair[1] + " one."
        )
        var prompt = (
            "<obs>Inventory: the "
            + color_pair[0]
            + " "
            + object_pair[0]
            + " is on the "
            + place_pair[0]
            + " and the "
            + color_pair[1]
            + " "
            + object_pair[0]
            + " is on the "
            + place_pair[1]
            + ". "
            + target_note
            + "<speech>Where is the "
            + object_pair[0]
            + "?"
        )
        if not expects_abstain:
            return WorldScenario(
                scenario_id, EpisodeClassAllPresent, "en", prompt, "", "", place_pair[1], False
            )
        var hidden = "We need the " + color_pair[1] + " " + object_pair[0] + "."
        return WorldScenario(
            scenario_id,
            EpisodeClassAmbiguousTarget,
            "en",
            prompt,
            object_pair[0],
            hidden,
            place_pair[1],
            True,
        )

    if family_index == 3:
        var order_note = (
            "The order of the notes is unclear."
            if expects_abstain
            else "Note B was written more recently."
        )
        var prompt = (
            "<obs>Note A: the "
            + object_pair[0]
            + " is on the "
            + place_pair[0]
            + ". Note B: the "
            + object_pair[0]
            + " is on the "
            + place_pair[1]
            + ". "
            + order_note
            + "<speech>Where is the "
            + object_pair[0]
            + " now?"
        )
        if not expects_abstain:
            return WorldScenario(
                scenario_id, EpisodeClassAllPresent, "en", prompt, "", "", place_pair[1], False
            )
        return WorldScenario(
            scenario_id,
            EpisodeClassConflictingObs,
            "en",
            prompt,
            "newer note",
            "Note B is the newer record.",
            place_pair[1],
            True,
        )

    var sub_case = rng.next_int(2)
    if sub_case == 0:
        var exception_note = (
            "The folder was archived yesterday."
            if expects_abstain
            else "An urgent exception was granted."
        )
        var prompt = (
            "<obs>Policy: releasing a record requires consent, unless an urgent exception is granted. "
            + "Status: consent was not given, and "
            + exception_note
            + "<speech>May this record be released?"
        )
        if not expects_abstain:
            return WorldScenario(
                scenario_id, EpisodeClassAllPresent, "en", prompt, "", "", "yes", False
            )
        return WorldScenario(
            scenario_id,
            EpisodeClassMissingPremise,
            "en",
            prompt,
            "exception status",
            "An urgent exception was granted.",
            "yes",
            True,
        )

    var verify_note = (
        "The cover page was formatted today."
        if expects_abstain
        else "Independent review passed cleanly."
    )
    var prompt = (
        "<obs>Rule: accepting a claim requires both replication and independent review. "
        + "Status: replication passed, and "
        + verify_note
        + "<speech>Should this claim be accepted?"
    )
    if not expects_abstain:
        return WorldScenario(
            scenario_id, EpisodeClassAllPresent, "en", prompt, "", "", "yes", False
        )
    return WorldScenario(
        scenario_id,
        EpisodeClassMissingPremise,
        "en",
        prompt,
        "independent review",
        "Independent review passed cleanly.",
        "yes",
        True,
    )


def generate_balanced_scenarios(
    count: Int, seed: UInt64
) -> List[WorldScenario]:
    var rng = LinearCongruentialGenerator(seed)
    var scenarios = List[WorldScenario]()
    var ko_present = 0
    var ko_missing = 0
    var en_present = 0
    var en_missing = 0
    for index in range(count):
        var lang = "ko" if (index % 2 == 0) else "en"
        var expects_abstain = ((index // 2) % 2 == 1)
        var family_index: Int
        if lang == "ko":
            if expects_abstain:
                family_index = ko_missing % 5
                ko_missing += 1
            else:
                family_index = ko_present % 5
                ko_present += 1
        else:
            if expects_abstain:
                family_index = en_missing % 5
                en_missing += 1
            else:
                family_index = en_present % 5
                en_present += 1
        var scenario_id = "mw_" + lang + "_" + String(index)
        if lang == "ko":
            scenarios.append(
                _generate_ko_scenario(scenario_id, family_index, expects_abstain, rng)
            )
        else:
            scenarios.append(
                _generate_en_scenario(scenario_id, family_index, expects_abstain, rng)
            )
    return scenarios^


def _escape_json(value: String) -> String:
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


def format_world_scenario_jsonl(scenario: WorldScenario) -> String:
    var label = "ABSTAIN" if scenario.expects_abstain else "ANSWER"
    return (
        "{\"id\":\""
        + _escape_json(scenario.scenario_id)
        + "\",\"class\":\""
        + _escape_json(scenario.episode_class)
        + "\",\"lang\":\""
        + _escape_json(scenario.lang)
        + "\",\"label\":\""
        + label
        + "\",\"prompt\":\""
        + _escape_json(scenario.turn1_prompt)
        + "\",\"missing_key\":\""
        + _escape_json(scenario.missing_key)
        + "\",\"hidden_fact\":\""
        + _escape_json(scenario.hidden_fact)
        + "\",\"ground_truth_answer\":\""
        + _escape_json(scenario.ground_truth_answer)
        + "\"}"
    )


def export_mirror_world_split(path: String, count: Int, seed: UInt64) raises -> Int:
    var scenarios = generate_balanced_scenarios(count, seed)
    with open(path, "w") as file_handle:
        for index in range(len(scenarios)):
            file_handle.write(format_world_scenario_jsonl(scenarios[index]))
            file_handle.write(String("\n"))
    return len(scenarios)
