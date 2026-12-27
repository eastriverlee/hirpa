"""Level 2 world-model scenario generator (scaffold).

A scenario is a small structured script describing a scene — its cast,
setting, and the sequence of beats (sentences) that play out. Given a
scenario card, the generator fills slot placeholders with concrete
character / setting choices and emits a multi-sentence document.

Relation to Level 1 slot-filling: slot_filling produces **one-
sentence** templates. A scenario card is a list of those templates
bound together by **shared character / setting bindings** — the same
`{char1}` refers to the same person across all beats of the scenario.
This gives multi-sentence corpus text that is internally consistent
without requiring a true world-state simulator.

Scope of this initial cut: English-only hand-curated cards. True
multi-turn dialogue simulation with state and coherence scoring
(architecture.md §5.1 Level 2 spec) requires an LLM judge and scenario
YAML library — deferred to when the training loop actually runs.

Placeholders recognized in beat templates:
- `{char1}`, `{char2}`, `{char3}` — bound per-scenario to distinct
  names sampled from the card's `character_pool`.
- `{setting}` — bound to one value sampled from `setting_pool`.
"""

from std.random import random_si64


struct ScenarioCard(Copyable, Movable):
    var scenario_id: String
    var character_pool: List[String]
    var setting_pool: List[String]
    var beat_templates: List[String]

    def __init__(
        out self,
        var scenario_id: String,
        var character_pool: List[String],
        var setting_pool: List[String],
        var beat_templates: List[String],
    ):
        self.scenario_id = scenario_id^
        self.character_pool = character_pool^
        self.setting_pool = setting_pool^
        self.beat_templates = beat_templates^

    def __init__(out self, *, deinit move: Self):
        self.scenario_id = move.scenario_id^
        self.character_pool = move.character_pool^
        self.setting_pool = move.setting_pool^
        self.beat_templates = move.beat_templates^

    def __init__(out self, *, copy: Self):
        self.scenario_id = String(copy.scenario_id)
        self.character_pool = copy.character_pool.copy()
        self.setting_pool = copy.setting_pool.copy()
        self.beat_templates = copy.beat_templates.copy()


def _pick_distinct_characters(
    pool: List[String], count: Int,
) raises -> List[String]:
    if count > len(pool):
        raise Error("_pick_distinct_characters: not enough characters in pool")
    var used_indices = List[Int]()
    var picked = List[String]()
    for _ in range(count):
        while True:
            var candidate_index = Int(random_si64(0, Int64(len(pool) - 1)))
            var already_used = False
            for known_index in range(len(used_indices)):
                if used_indices[known_index] == candidate_index:
                    already_used = True
            if not already_used:
                used_indices.append(candidate_index)
                picked.append(String(pool[candidate_index]))
                break
    return picked^


def _pick_one(pool: List[String]) raises -> String:
    if len(pool) == 0:
        raise Error("_pick_one: empty pool")
    var picked_index = Int(random_si64(0, Int64(len(pool) - 1)))
    return String(pool[picked_index])


def _substitute_placeholder(
    text: String, placeholder: String, replacement: String
) -> String:
    var text_bytes = text.as_bytes()
    var placeholder_bytes = placeholder.as_bytes()
    var placeholder_length = len(placeholder_bytes)
    var result = String("")
    var offset = 0
    while offset < len(text_bytes):
        if offset + placeholder_length <= len(text_bytes):
            var matches = True
            for inner_offset in range(placeholder_length):
                if text_bytes[offset + inner_offset] != placeholder_bytes[inner_offset]:
                    matches = False
                    break
            if matches:
                result += replacement
                offset += placeholder_length
                continue
        result += chr(Int(text_bytes[offset]))
        offset += 1
    return result


def fill_beat(
    template: String,
    character_bindings: List[String],
    setting_binding: String,
) -> String:
    var result = String(template)
    if len(character_bindings) >= 1:
        result = _substitute_placeholder(result, String("{char1}"), character_bindings[0])
    if len(character_bindings) >= 2:
        result = _substitute_placeholder(result, String("{char2}"), character_bindings[1])
    if len(character_bindings) >= 3:
        result = _substitute_placeholder(result, String("{char3}"), character_bindings[2])
    result = _substitute_placeholder(result, String("{setting}"), setting_binding)
    return result


def _count_distinct_character_slots(card: ScenarioCard) -> Int:
    var uses_char_1 = False
    var uses_char_2 = False
    var uses_char_3 = False
    for template_index in range(len(card.beat_templates)):
        var template = card.beat_templates[template_index]
        var template_bytes = template.as_bytes()
        for offset in range(len(template_bytes) - 6):
            if template_bytes[offset] == UInt8(ord("{")):
                if template_bytes[offset + 1] == UInt8(ord("c")):
                    if template_bytes[offset + 5] == UInt8(ord("1")):
                        uses_char_1 = True
                    if template_bytes[offset + 5] == UInt8(ord("2")):
                        uses_char_2 = True
                    if template_bytes[offset + 5] == UInt8(ord("3")):
                        uses_char_3 = True
    var distinct = 0
    if uses_char_1:
        distinct += 1
    if uses_char_2:
        distinct += 1
    if uses_char_3:
        distinct += 1
    return distinct


def generate_scenario_text(card: ScenarioCard) raises -> String:
    var distinct_characters = _count_distinct_character_slots(card)
    var character_bindings = _pick_distinct_characters(
        card.character_pool, distinct_characters
    )
    var setting_binding = _pick_one(card.setting_pool)
    var filled = String("")
    for template_index in range(len(card.beat_templates)):
        var beat = fill_beat(
            card.beat_templates[template_index],
            character_bindings,
            setting_binding,
        )
        if template_index > 0:
            filled += String(" ")
        filled += beat
    return filled


def _park_meeting_scenario() raises -> ScenarioCard:
    var characters = List[String]()
    characters.append(String("Alice"))
    characters.append(String("Bob"))
    characters.append(String("Carol"))
    characters.append(String("Dave"))
    characters.append(String("Eve"))
    var settings = List[String]()
    settings.append(String("park"))
    settings.append(String("garden"))
    settings.append(String("riverside"))
    var beats = List[String]()
    beats.append(String("{char1} walked to the {setting} on a sunny afternoon."))
    beats.append(String("{char2} was already sitting on a bench there."))
    beats.append(String("They waved to each other and began to talk about the weather."))
    beats.append(String("After an hour {char1} had to leave, and {char2} stayed to enjoy the {setting}."))
    return ScenarioCard(
        String("park_meeting"), characters^, settings^, beats^
    )


def _cooking_lesson_scenario() raises -> ScenarioCard:
    var characters = List[String]()
    characters.append(String("Grace"))
    characters.append(String("Henry"))
    characters.append(String("Iris"))
    characters.append(String("Jack"))
    var settings = List[String]()
    settings.append(String("kitchen"))
    settings.append(String("cooking school"))
    settings.append(String("cafe"))
    var beats = List[String]()
    beats.append(String("{char1} and {char2} met at the {setting} to try a new recipe."))
    beats.append(String("{char1} read the instructions while {char2} measured the ingredients."))
    beats.append(String("They stirred the batter together and watched it rise in the oven."))
    beats.append(String("When it was ready, {char1} and {char2} shared the first slice with pride."))
    return ScenarioCard(
        String("cooking_lesson"), characters^, settings^, beats^
    )


def _library_study_scenario() raises -> ScenarioCard:
    var characters = List[String]()
    characters.append(String("Liam"))
    characters.append(String("Mia"))
    characters.append(String("Nate"))
    characters.append(String("Olivia"))
    var settings = List[String]()
    settings.append(String("library"))
    settings.append(String("study hall"))
    settings.append(String("campus cafe"))
    var beats = List[String]()
    beats.append(String("{char1} arrived at the {setting} early to find a quiet seat."))
    beats.append(String("A little later {char2} joined and opened a thick textbook."))
    beats.append(String("{char3} showed up with coffee for all three of them."))
    beats.append(String("They studied until the {setting} began to close for the evening."))
    return ScenarioCard(
        String("library_study"), characters^, settings^, beats^
    )


def default_scenario_library() raises -> List[ScenarioCard]:
    var library = List[ScenarioCard]()
    library.append(_park_meeting_scenario())
    library.append(_cooking_lesson_scenario())
    library.append(_library_study_scenario())
    return library^


def generate_random_scenario_text(
    library: List[ScenarioCard],
) raises -> String:
    if len(library) == 0:
        raise Error("generate_random_scenario_text: empty library")
    var picked_index = Int(random_si64(0, Int64(len(library) - 1)))
    return generate_scenario_text(library[picked_index])
