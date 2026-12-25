"""Rates cards from what is printed on them, so it can draft a set it has never seen."""

import json
import sys
from pathlib import Path

COLORS = "WUBRG"
REMOVAL = ("destroy target", "exile target", "damage to target", "damage to any target", "fights")
FEATURES = ["mythic", "rare", "uncommon", "basic", "land", "creature", "removal", "cards", "mana_value", "stats"]


def number(x: str | None) -> float:
    return float(x) if x and x.isdigit() else 0.0


def card_features(card: dict) -> list[float]:
    kind, text = card["type_line"] or "", (card["oracle_text"] or "").lower()
    return [
        float(card["rarity"] == "mythic"),
        float(card["rarity"] == "rare"),
        float(card["rarity"] == "uncommon" and "Basic" not in kind),
        float("Basic" in kind),
        float("Land" in kind and "Basic" not in kind),
        float("Creature" in kind),
        float(any(phrase in text for phrase in REMOVAL)),
        float("draw" in text),
        card["mana_value"] or 0.0,
        number(card["power"]) + number(card["toughness"]) if "Creature" in kind else 0.0,
    ]


def set_features(cards: dict[str, dict]) -> dict[str, list[float]]:
    """Every card's features, relative to the average card in its set."""
    raw = {name: card_features(c) for name, c in cards.items()}
    average = [sum(column) / len(raw) for column in zip(*raw.values())]
    return {name: [x - a for x, a in zip(f, average)] for name, f in raw.items()}


def on_color(card: dict, pool: dict[str, int], cards: dict[str, dict]) -> float:
    """How many more cards in the pool share the card's colors than an average color has."""
    count = dict.fromkeys(COLORS, 0)
    for name, n in pool.items():
        for c in cards[name]["color"] or "":
            count[c] += n
    mine = card["color"] or ""
    return sum(count[c] for c in mine) / len(mine) - sum(count.values()) / len(COLORS) if mine else 0.0


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def answer(row: dict, cards: dict[str, dict], features: dict[str, list[float]], model: dict) -> dict:
    slot = str(14 * row["pack_number"] + row["pick_number"])
    pool = sum(n * dot(model["win"], features[name]) for name, n in row["pool"].items())
    expected = model["expected"][slot]
    return {
        "draft_id": row["draft_id"],
        "shift": {name: pool + dot(model["win"], features[name]) - expected for name in row["pack"]},
        "pick": {
            name: dot(model["pick"], [*features[name], on_color(cards[name], row["pool"], cards)])
            for name in row["pack"]
        },
    }


def main(folder_in: str = "/in", folder_out: str = "/out", folder_model: str = "/model") -> None:
    model = json.loads((Path(folder_model) / "model.json").read_text())
    cards = {c["name"]: c for c in json.loads((Path(folder_in) / "cards.json").read_text())}
    features = set_features(cards)
    with open(Path(folder_in) / "rows.jsonl") as rows, open(Path(folder_out) / "answers.jsonl", "w") as out:
        out.writelines(json.dumps(answer(json.loads(line), cards, features, model)) + "\n" for line in rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
