# How the model works

## The score of a card

Every chip gives each card in the pack a total for the pool plus that card. A recipe adds its chips up:

    shift = Σ dial / 5 · weight · (total − expected)

`shift` is a change to the drafter's win rate, on the logit scale. `expected` is what an average drafter has by that
pick, so a shift of 0 is an average draft so far.

- **Result scoring** adds the shift at the card taken to the baseline and predicts the event's match record.
- **Pick scoring** multiplies the shifts across the pack by one number, `pick_scale`, and reads them as the odds of each
  card being taken. Every chip and recipe shares that number, so a dial means the same in both scorings.

One pick per draft is scored: P1p1 to P1p8 or P2p1 to P2p4, chosen by a hash of the draft's id. `pool` below is what the
drafter had before that pick.

## Quality chips

`deq`, `gih`, `gp`, `oh`, `npr` and `pe` add up one number per card. Win rates enter as logits. Values are relative to
the average card in the set's scored pools and picks; basic lands and cards without a value count as that average.

What an average drafter has depends on the pick, and it isn't 0: early picks bring better cards. One curve covers it for
every chip, in points of DEq:

    pick equity(p) = 2 · (1 − (p − 1) / 13)²        p = 1 to 14, the same in every pack

A quality chip has two numbers that tie its units to that curve: `zero`, its value for a card with no pick equity, and
`per_point`, its units per point. With `n` nonbasic cards in the pool plus pick:

    expected = zero · n + per_point · (sum of pick equity up to this pick)

`weight`, `zero` and `per_point` are fitted together to match records, on all training sets at once.
`pe` is the exception: its published weight is 60% of the fitted one, because it works best behind another quality chip.

`tier` works the same way, in letter steps from F to A+. Each list gets its own `zero` and `per_point`, from the average
grade of the cards taken at each pick, and every list has the same weight.

## GP WR in archetypes

`inar` starts from the `gp` total and moves each card toward its win rate in the archetypes the pool leans to:

    total = Σ GP WR + (Σ lean) · (Σ archetype win rates) / (cards + 3)

`lean` is a card's share of decks in each archetype minus the field's share. An archetype win rate is relative to the
card's own GP WR. Where a card has no reported win rate for an archetype, it gets the rate of its games outside the
reported ones. It is fitted like the other quality chips.

## The other chips

These adjust a quality chip instead of rating cards on their own.

| chip | total |
|---|---|
| `colors` | (Σ pips² − (total pips)² / 5) / (total pips + 5), summing over the five colors |
| `arch` | \|Σ lean\|² / (cards + 3) |
| `iwd` | Σ IWD |
| `deck` | Σ how much better than average the decks that play the card are |

`colors` and `arch` cover the whole pool plus the card, so they reward a pool that agrees with itself. A hybrid symbol
splits evenly among its colors.

`expected` is the chip's average total at each scored pick, averaged over the training sets. The weight isn't fitted to
results. It is set so that these chips have the same say: adding one at dial 5 to a quality chip at dial 5 changes 25% of
picks, averaged over six quality chips. That is about what a second quality chip does at its own fit. `arch` is the
exception: its weight is 2.5 times that size, so that following the pool's archetypes makes a visible difference.

## The baseline

The zero line is what the drafter's skill predicts. It starts from 17lands' win rate bucket with this event's own games
taken out, shrunk toward the set's average. Then each rank, and each pair of games and win rate buckets, gets the
adjustment that fits the scored drafts best. Every entry's predictions get the same adjustments, fitted to that entry, so
knowing who is drafting gains nothing. What counts is how a model separates cards and pools among similar drafters.
Basic lands cost a small fixed amount.

## Scores

- **Result** is the log likelihood gained over the baseline, per draft. 90 is par: the gain of the best card values
  anyone could have picked in hindsight, with the same skill adjustments, corrected for overfitting.
- **Pick** is the share of a uniform pick's uncertainty that the model removes.

The published weights were fitted on the sets listed in the fit file, so scores on those sets are in-sample. Three
shared numbers per chip on several hundred thousand drafts leave little room to overfit, but the card data for a finished
set also includes the drafts being scored.
