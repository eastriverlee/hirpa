"""Level 1 grammar-aware slot-filling for corpus text generation.

Produces raw training text by filling `{slot}` placeholders in a small
bank of templates with values drawn from a slot dictionary. This is
the §5.1 Level 1 pipeline: programmatically diverse, grammatically
well-formed text with near-zero annotation cost. Unlike the Level 1.5
`verifiable_tasks` module, the output here is **corpus prose** (used
for Phase 0 autoencoder warm-up) — not Q/A pairs.

Scope of this initial cut: English templates only. True multilingual
slot-filling needs language-specific agreement rules (Korean 조사,
Spanish gender, German case declension, …) which belong in a later
`slot_filling_ko.mojo` / `slot_filling_es.mojo` etc. once the Phase 0
pipeline proves useful on English.

Template syntax: `"The {animal} is {color}."` — slot names delimited
by `{...}`. Literal text can contain any Unicode (templates iterate
UTF-8 codepoints, not bytes). Nested braces are not supported.
"""

from std.random import random_si64

from src.data.tokenizer import _decode_utf8_codepoint


struct Template(Copyable, Movable):
    var literal_segments: List[String]
    var slot_names: List[String]

    def __init__(
        out self,
        var literal_segments: List[String],
        var slot_names: List[String],
    ):
        self.literal_segments = literal_segments^
        self.slot_names = slot_names^

    def __init__(out self, *, deinit move: Self):
        self.literal_segments = move.literal_segments^
        self.slot_names = move.slot_names^

    def __init__(out self, *, copy: Self):
        self.literal_segments = copy.literal_segments.copy()
        self.slot_names = copy.slot_names.copy()


def parse_template(pattern: String) raises -> Template:
    var literal_segments = List[String]()
    var slot_names = List[String]()
    var current_literal = String("")
    var current_slot_name = String("")
    var in_slot = False
    var bytes = pattern.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(pattern, offset)
        var codepoint = decoded.codepoint
        offset += decoded.byte_length
        if not in_slot and codepoint == Int(ord("{")):
            literal_segments.append(current_literal)
            current_literal = String("")
            current_slot_name = String("")
            in_slot = True
            continue
        if in_slot and codepoint == Int(ord("}")):
            slot_names.append(current_slot_name)
            current_slot_name = String("")
            in_slot = False
            continue
        if in_slot:
            current_slot_name += chr(codepoint)
        else:
            current_literal += chr(codepoint)
    if in_slot:
        raise Error("parse_template: unclosed slot in pattern")
    literal_segments.append(current_literal)
    return Template(literal_segments^, slot_names^)


struct SlotDictionary(Movable):
    var slot_names: List[String]
    var slot_values: List[List[String]]

    def __init__(out self):
        self.slot_names = List[String]()
        self.slot_values = List[List[String]]()

    def __init__(out self, *, deinit move: Self):
        self.slot_names = move.slot_names^
        self.slot_values = move.slot_values^

    def add(mut self, name: String, var values: List[String]):
        self.slot_names.append(name)
        self.slot_values.append(values^)

    def sample(self, name: String) raises -> String:
        for name_index in range(len(self.slot_names)):
            if self.slot_names[name_index] == name:
                var last_value_index = len(self.slot_values[name_index]) - 1
                var picked_index = Int(random_si64(0, Int64(last_value_index)))
                return String(self.slot_values[name_index][picked_index])
        raise Error("SlotDictionary.sample: slot name not found")


def fill_template(template: Template, dictionary: SlotDictionary) raises -> String:
    var result = String("")
    var slot_count = len(template.slot_names)
    for slot_index in range(slot_count):
        result += template.literal_segments[slot_index]
        result += dictionary.sample(template.slot_names[slot_index])
    result += template.literal_segments[slot_count]
    return result


def default_english_templates() raises -> List[Template]:
    var templates = List[Template]()
    templates.append(parse_template(String("The {animal} is {color}.")))
    templates.append(parse_template(String("{name} likes {food}.")))
    templates.append(parse_template(String("I saw a {color} {animal} in the {place}.")))
    templates.append(parse_template(String("{greeting}, {name}!")))
    templates.append(parse_template(String("The {color} {object} is on the {place}.")))
    templates.append(parse_template(String("{name} put the {object} in the {place}.")))
    templates.append(parse_template(String("{name} and {other_name} are {relation}.")))
    templates.append(parse_template(String("A {animal} eats {food} in the {place}.")))
    return templates^


def _appended_list(var values: List[String]) -> List[String]:
    return values^


def default_english_slot_dictionary() raises -> SlotDictionary:
    var dictionary = SlotDictionary()

    var animals = List[String]()
    animals.append(String("cat"))
    animals.append(String("dog"))
    animals.append(String("bird"))
    animals.append(String("fox"))
    animals.append(String("rabbit"))
    animals.append(String("horse"))
    animals.append(String("cow"))
    animals.append(String("sheep"))
    dictionary.add(String("animal"), animals^)

    var colors = List[String]()
    colors.append(String("red"))
    colors.append(String("blue"))
    colors.append(String("green"))
    colors.append(String("yellow"))
    colors.append(String("black"))
    colors.append(String("white"))
    colors.append(String("orange"))
    colors.append(String("purple"))
    dictionary.add(String("color"), colors^)

    var names = List[String]()
    names.append(String("Alice"))
    names.append(String("Bob"))
    names.append(String("Carol"))
    names.append(String("Dave"))
    names.append(String("Eve"))
    names.append(String("Frank"))
    names.append(String("Grace"))
    names.append(String("Henry"))
    dictionary.add(String("name"), names^)

    var other_names = List[String]()
    other_names.append(String("Iris"))
    other_names.append(String("Jack"))
    other_names.append(String("Karen"))
    other_names.append(String("Liam"))
    other_names.append(String("Mia"))
    other_names.append(String("Nate"))
    dictionary.add(String("other_name"), other_names^)

    var foods = List[String]()
    foods.append(String("apples"))
    foods.append(String("bread"))
    foods.append(String("cheese"))
    foods.append(String("pasta"))
    foods.append(String("rice"))
    foods.append(String("fish"))
    foods.append(String("salad"))
    foods.append(String("soup"))
    dictionary.add(String("food"), foods^)

    var places = List[String]()
    places.append(String("house"))
    places.append(String("garden"))
    places.append(String("park"))
    places.append(String("forest"))
    places.append(String("kitchen"))
    places.append(String("street"))
    places.append(String("beach"))
    places.append(String("mountain"))
    dictionary.add(String("place"), places^)

    var greetings = List[String]()
    greetings.append(String("Hello"))
    greetings.append(String("Hi"))
    greetings.append(String("Hey"))
    greetings.append(String("Greetings"))
    greetings.append(String("Good morning"))
    greetings.append(String("Good evening"))
    dictionary.add(String("greeting"), greetings^)

    var objects = List[String]()
    objects.append(String("book"))
    objects.append(String("chair"))
    objects.append(String("table"))
    objects.append(String("lamp"))
    objects.append(String("pen"))
    objects.append(String("cup"))
    objects.append(String("box"))
    objects.append(String("bag"))
    dictionary.add(String("object"), objects^)

    var relations = List[String]()
    relations.append(String("friends"))
    relations.append(String("siblings"))
    relations.append(String("neighbors"))
    relations.append(String("classmates"))
    relations.append(String("coworkers"))
    dictionary.add(String("relation"), relations^)

    return dictionary^


def generate_slot_filled_text(
    templates: List[Template],
    dictionary: SlotDictionary,
) raises -> String:
    var last_template_index = len(templates) - 1
    var picked_index = Int(random_si64(0, Int64(last_template_index)))
    return fill_template(templates[picked_index], dictionary)
