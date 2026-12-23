"""Command line.

draftbench data TRK                 download a set's public drafts and card sheet
draftbench test my.toml --set TRK   score a recipe on a set's drafts
draftbench fit TRK FRA MSH          refit the chips on the sets you have
"""

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from draftbench import fit as fitting
from draftbench import rows, sheets
from draftbench.chips import line_up
from draftbench.model import CURRENT_FIT, Model, load_fit, load_recipe
from draftbench.score import PAR_SCORE, score


def sheet_for(set_code: str, folder: Path) -> sheets.Sheet:
    path = folder / f"{set_code}.json"
    if not path.exists():
        raise ValueError(f"no sheet at {path}; run `draftbench data {set_code}` first")
    return sheets.load_sheet(path)


def data(args) -> None:
    for s in args.sets:
        print("sheet:", sheets.download_sheet(s, args.sheets))
        if not rows.draft_file(s).exists():
            subprocess.run([Path(sys.executable).parent / "spells", "add", s], check=True)
        print("drafts:", rows.draft_file(s))


def test(args) -> None:
    recipe = load_recipe(args.recipe)
    paths = dict(item.split("=", 1) for item in args.list)
    lists = {}
    for c in recipe.chips:
        if c["kind"] == "tier":
            lists[c["source"]] = sheets.read_tier_list(paths.get(c["source"], args.recipe.parent / c["source"]))
    for s in args.set:
        sheet = sheet_for(s, args.sheets)
        drafts = rows.load(s)
        scored = drafts.rows.since(args.since) if args.since else drafts.rows
        if not len(scored):
            raise ValueError(f"{s} has no drafts from {args.since} on; try an earlier --since")
        r = score(Model(recipe, line_up(sheet, drafts), load_fit(args.fit), lists), scored)
        print(f"{s}  {recipe.name}  result {r['result']:.1f}  pick {r['pick']:.1f}")
        print(f"  {r['gain']:.2f} millinats per draft over the baseline; {r['par']:.2f} scores {PAR_SCORE}")
        days = scored.df["draft_time"].dt.date()
        print(f"  {r['drafts']:,} drafts, {days.min()} to {days.max()}; card data from {sheet.date}")


def fit(args) -> None:
    sets = []
    for s in args.sets:
        sheet = sheet_for(s, args.sheets)
        drafts = rows.load(s)
        sets.append(fitting.TrainingSet(s, sheet.date.isoformat(), drafts.rows, line_up(sheet, drafts)))
        print(f"{s}: {len(drafts.rows):,} drafts")
    result = fitting.fit(sets, args.out.stem, print)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", args.out)


def main() -> None:
    p = argparse.ArgumentParser(prog="draftbench", description="Build, test and fit draft models from chips.")
    p.add_argument("--sheets", type=Path, default=sheets.SHEETS, help="folder of card sheets (default: sheets)")
    sub = p.add_subparsers(required=True)
    d = sub.add_parser("data", help="download a set's public drafts and card sheet")
    d.add_argument("sets", nargs="+", type=str.upper)
    d.set_defaults(run=data)
    t = sub.add_parser("test", help="score a recipe")
    t.add_argument("recipe", type=Path)
    t.add_argument("--set", nargs="+", type=str.upper, required=True)
    t.add_argument("--since", type=dt.date.fromisoformat, help="first draft date to score (default: all drafts)")
    t.add_argument("--fit", default=CURRENT_FIT, help="a published fit's name, or a .json file from `draftbench fit`")
    t.add_argument("--list", action="append", default=[], metavar="SOURCE=FILE", help="the CSV behind a tier list chip")
    t.set_defaults(run=test)
    f = sub.add_parser("fit", help="refit the chips")
    f.add_argument("sets", nargs="+", type=str.upper)
    f.add_argument("--out", type=Path, default=Path("my-fit.json"))
    f.set_defaults(run=fit)
    args = p.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError) as e:
        sys.exit(str(e))
