# Draftbench kit

Build a Magic draft model from a few chips and test it on 17lands' public draft data, the way
[Draft Bench](https://magic-flea.com/draftbench/) does. The code here is the whole model: what each chip reads, how it
is fitted, and how a model is scored.

## Quickstart

You need Python 3.13 and [PDM](https://pdm-project.org).

```bash
pdm install
pdm run draftbench data TRK                            # public drafts from 17lands, and the card sheet
pdm run draftbench test examples/deq.toml --set TRK    # score a recipe
```

## Recipes

A recipe is one to three chips, each with a dial from −10 to 10. Dial 5 is the chip's fitted weight, 0 turns it off, and
a negative dial flips it.

```toml
name = "DEq, colors and archetypes"

[[chip]]
kind = "deq"
dial = 4

[[chip]]
kind = "colors"
dial = 2
```

| kind | what it reads |
|---|---|
| `deq` | [DEq](https://magic-flea.com/on-draft/) |
| `gih`, `gp`, `oh` | 17lands' GIH WR, GP WR and OH WR |
| `npr` | NPR, how strongly top players prefer the card |
| `pe` | pick equity, from how early the card is taken |
| `inar` | GP WR in the archetypes your pool leans to |
| `tier` | a tier list: a CSV with `name` and `grade` columns, named by `source` |
| `colors` | how well the pool and the card agree on colors |
| `arch` | how well the pool and the card agree on archetypes |
| `iwd` | improvement when drawn |
| `deck` | how good the decks that play the card usually are |

An optional `skill` from 0 to 10 sets how much the drafter's own record counts. 5 is the baseline's weight.

`draftbench test` prints two scores. **Result** is how much better the model predicts match records than the drafter's
skill alone, where 90 is par. **Pick** is how well it predicts the card taken, from 0 (every card alike) to 100.

## Pretrained models

You can also train any model you like and submit it as a Docker image. Entries aren't open yet, but the format is here
so you can start. [Pretrained models](docs/pretrained.md) has the rules, and
[`examples/pretrained/`](examples/pretrained) is a small working bot:

```bash
pdm run draftbench data TRK
docker build --platform linux/amd64 -t my-bot examples/pretrained
pdm run draftbench check my-bot --set TRK --rows 0 --out answers.jsonl    # run it under the rules
pdm run draftbench test answers.jsonl --set TRK                           # score it
```

## Your own chip

A chip is a function that gives every card in the pack a total for the pool plus that card. Add it to `CHIPS` in
[`draftbench/chips.py`](draftbench/chips.py), then fit it and use it like any other:

```bash
pdm run draftbench fit TRK FRA --out my-fit.json
pdm run draftbench test my-recipe.toml --set TRK --fit my-fit.json
```

The published weights, in [`draftbench/fits/`](draftbench/fits), come from our own fit on nine sets. Card sheets are only
published for the sets in the model builder, so your fit will come out a little different.

[How the model works](docs/model.md) has the formulas.

## License

MIT. The draft data is [17lands'](https://www.17lands.com/public_datasets), under its own license.
