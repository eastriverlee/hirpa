"""Export pure-Mojo Jev-style decision train and OOD contrast-group JSONLs.

Usage:
    pixi run mojo run -I . scripts/export_decision_suite.mojo \
        <train_out> <ood_out> <groups_per_role_train> <groups_per_role_ood> <seed>
"""

from std.collections import Dict, List
from std.random import seed as seed_rng
from std.sys import argv

from src.data.decision_tasks import format_decision_jsonl, generate_decision_group


def _languages() -> List[String]:
    var items = List[String]()
    items.append(String("en"))
    items.append(String("ko"))
    items.append(String("ja"))
    return items^


def _emit_decision_split(
    output_path: String, groups_per_role: Int, is_ood: Bool
) raises -> Dict[String, Int]:
    var languages = _languages()
    var role_counts = Dict[String, Int]()
    var group_index = 0
    with open(output_path, "w") as writer:
        for role_index in range(6):
            for local_index in range(groups_per_role):
                var language = languages[local_index % len(languages)].copy()
                var group = generate_decision_group(
                    role_index, group_index, language, is_ood
                )
                for item_index in range(len(group)):
                    writer.write(format_decision_jsonl(group[item_index]))
                    writer.write(String("\n"))
                    var role = group[item_index].role.copy()
                    role_counts[role] = role_counts.get(role, 0) + 1
                group_index += 1
    return role_counts^


def main() raises:
    var args = argv()
    if len(args) < 6:
        raise Error(
            "Expected: export_decision_suite.mojo <train_out> <ood_out> <groups_per_role_train> <groups_per_role_ood> <seed>"
        )
    var train_out = String(args[1])
    var ood_out = String(args[2])
    var train_groups = Int(String(args[3]))
    var ood_groups = Int(String(args[4]))
    var rng_seed = Int(String(args[5]))

    seed_rng(rng_seed)
    var train_counts = _emit_decision_split(train_out, train_groups, False)
    seed_rng(rng_seed + 777777)
    var ood_counts = _emit_decision_split(ood_out, ood_groups, True)

    var train_total = 0
    for entry in train_counts.items():
        train_total += entry.value
    var ood_total = 0
    for entry in ood_counts.items():
        ood_total += entry.value

    print("decision_train_items:", train_total)
    print("decision_ood_items:", ood_total)
    for entry in ood_counts.items():
        print("ood_role", entry.key, entry.value)
