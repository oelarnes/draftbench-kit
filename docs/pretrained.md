# Pretrained models

A pretrained model is a Docker image that reads scored rows and writes answers. Train it however you like, on whatever
data you like. Entries aren't open yet.

## What it reads

`/in/rows.jsonl` has one JSON object per line, one line per draft:

```json
{"draft_id": "00000c00e1034a74a5abe36cebb1113b", "draft_time": "2026-11-16 01:09:20", "rank": "diamond",
 "user_n_games_bucket": 100, "user_game_win_rate_bucket": 0.48, "pack_number": 0, "pick_number": 5,
 "pool": {"Common Goal": 1, "Xenobotanist": 1}, "pack": {"Plains": 1, "Shuttle Ace": 1, "Xenobotanist": 1},
 "history": [{"pack_number": 0, "pick_number": 0, "pack": {"Common Goal": 1, "Amok Time": 1}, "pick": "Common Goal"}]}
```

`pool` and `pack` count copies by card name; the example leaves out most cards and picks. Packs and
picks count from 0, as in 17lands' files. `rank` and `user_game_win_rate_bucket` can be null, and the win rate has this
event's own games taken out. The match record and the card taken at the scored pick are not included.

`history` has every earlier pick of the draft in order, with the whole pack and the card taken, so a model can use the
cards the drafter passed. Your model still answers only for the scored pick, in `pack`. 17lands' files are missing a few
picks, so go by `pack_number` and `pick_number` rather than by position in the list; `pool` is always complete.

`/in/cards.json` is a list with Scryfall's data for every card in the set's draft file, under the same names: cost,
types, text, power, rarity and so on.

`draftbench rows TRK` writes both files for a set you have.

## What it writes

`/out/answers.jsonl`, one line per row, in any order:

```json
{"draft_id": "00000c00e1034a74a5abe36cebb1113b",
 "shift": {"Plains": -0.05, "Shuttle Ace": 0.03, "Xenobotanist": 0.01},
 "pick": {"Plains": -4.0, "Shuttle Ace": 1.2, "Xenobotanist": 0.4}}
```

Every card in the pack needs a value in both maps, and shifts and picks must be between -100 and 100.

- **`shift`** is the change to the drafter's win rate if they take the card, on the logit scale. Send **`win_rate`**
  instead, from 0 to 1, if your model predicts that directly. Use the same one in every line.
- **`pick`** is a logit for the card being taken. A card's probability is proportional to its copies in the pack times
  `exp(pick)`.

## How it is scored

**Result** uses the value at the card taken to predict the match record. Before scoring, Draft Bench adds the overall
level, and a level for each rank and each skill group, that fit your answers best. The baseline and recipes get the same. So you
don't need to guess how much this set's drafters win, and there is nothing to gain from predicting it.

**Pick** uses your logits as they are, so confidence counts. Basic lands need a low value of their own.

Both are on the same scale as recipes; see [how the model works](model.md#scores).

The card taken says something about the drafter's skill too, since weaker players take weaker cards. No scoring rule
removes that.

## Rules

`draftbench check IMAGE --set TRK` runs your image under these rules:

| | |
|---|---|
| platform | linux/amd64, on CPU |
| `/model` | everything the model learned, up to 50 MB |
| image | up to 2 GB unpacked, including `/model` |
| output | up to 2 GB and 1,000 files in `/out` |
| time | 60 seconds, plus 10 seconds per 1,000 rows |
| memory | 4 GB, with 2 CPUs |
| network | none |
| files | read-only except `/out` and `/tmp`; it doesn't run as root |

Each row has to be answered on its own. The other rows show what the field is drafting, which a model at the deadline
couldn't know. The check runs your image again on half the rows and compares the answers.

## Training

The kit scores one pick per draft, but the public files have every pick. `draftbench.protocol.from_wide` turns a draft's
rows of 17lands' draft file, up to any pick, into the format above, so you can train on what the model
will read. Run the skill columns through `draftbench.skill.debiased_skill` first: 17lands' own win rate bucket includes
the games you are trying to predict.

[`examples/pretrained/`](../examples/pretrained) rates cards only from what is printed on them, so it can draft a set
nobody has played. Its weights come from the eight sets before TRK. On TRK it scores 1.6 for result and 16.3 for pick:
enough to guess what people take, but not what wins. To retrain it, add each set's drafts with `pdm run spells add SOS`
and run `pdm run python examples/pretrained/train.py SOS MSH FRA`.
