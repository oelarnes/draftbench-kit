"""Command line.

draftbench data TRK                 download a set's public drafts and card sheet
draftbench test my.toml --set TRK   score a recipe, or a pretrained model's answers
draftbench fit TRK FRA MSH          refit the chips on the sets you have
draftbench rows TRK                 write the rows a pretrained model reads
draftbench check IMAGE --set TRK    run a pretrained model's image and check its answers
"""

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from draftbench import fit as fitting
from draftbench import protocol, rows, sheets
from draftbench.check import SECONDS_PER_1000, check
from draftbench.chips import line_up
from draftbench.model import CURRENT_FIT, Model, load_fit, load_recipe
from draftbench.score import PAR_SCORE, score, score_answers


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


def scored_rows(set_code: str, since: dt.date | None) -> tuple[rows.DraftData, rows.Rows]:
    drafts = rows.load(set_code)
    scored = drafts.rows.since(since) if since else drafts.rows
    if not len(scored):
        raise ValueError(f"{set_code} has no drafts from {since} on; try an earlier --since")
    return drafts, scored


def report(set_code: str, name: str, r: dict, scored: rows.Rows, note: str = "") -> None:
    print(f"{set_code}  {name}  result {r['result']:.1f}  pick {r['pick']:.1f}")
    print(f"  {r['gain']:.2f} millinats per draft over the baseline; {r['par']:.2f} scores {PAR_SCORE}")
    days = scored.df["draft_time"].dt.date()
    print(f"  {r['drafts']:,} drafts, {days.min()} to {days.max()}{note}")


def test(args) -> None:
    if args.model.suffix == ".jsonl":
        if len(args.set) > 1:
            raise ValueError("an answers file covers one set")
        _, scored = scored_rows(args.set[0], args.since)
        answers = protocol.read_answers(args.model, scored, strict=False)
        report(args.set[0], args.model.name, score_answers(answers, scored), scored)
        return
    recipe = load_recipe(args.model)
    paths = dict(item.split("=", 1) for item in args.list)
    lists = {}
    for c in recipe.chips:
        if c["kind"] == "tier":
            lists[c["source"]] = sheets.read_tier_list(paths.get(c["source"], args.model.parent / c["source"]))
    for s in args.set:
        sheet = sheet_for(s, args.sheets)
        drafts, scored = scored_rows(s, args.since)
        r = score(Model(recipe, line_up(sheet, drafts), load_fit(args.fit), lists), scored)
        report(s, recipe.name, r, scored, f"; card data from {sheet.date}")


def write_rows(args) -> None:
    folder = args.out or Path(f"{args.set}-in")
    _, scored = scored_rows(args.set, args.since)
    protocol.write_input(args.set, scored, rows.load_history(args.set, scored), folder)
    print(f"wrote {len(scored):,} rows and the set's cards to {folder}/")


def check_image(args) -> None:
    _, scored = scored_rows(args.set, args.since)
    if args.rows and args.rows < len(scored):
        keep = np.zeros(len(scored), dtype=bool)
        keep[np.linspace(0, len(scored) - 1, args.rows).astype(int)] = True
        scored = scored.where(keep)
    history = rows.load_history(args.set, scored)
    seconds = check(args.image, args.set, scored, history, args.out, print, args.runtime)
    print(f"passed: {len(scored):,} rows in {seconds:.1f} s (limit {SECONDS_PER_1000} s per 1,000, plus startup)")
    if args.out:
        print(f"wrote {args.out}")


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
    t = sub.add_parser("test", help="score a recipe or a pretrained model's answers")
    t.add_argument("model", type=Path, help="a recipe's .toml or an answers .jsonl")
    t.add_argument("--set", nargs="+", type=str.upper, required=True)
    t.add_argument("--since", type=dt.date.fromisoformat, help="first draft date to score (default: all drafts)")
    t.add_argument("--fit", default=CURRENT_FIT, help="a published fit's name, or a .json file from `draftbench fit`")
    t.add_argument("--list", action="append", default=[], metavar="SOURCE=FILE", help="the CSV behind a tier list chip")
    t.set_defaults(run=test)
    f = sub.add_parser("fit", help="refit the chips")
    f.add_argument("sets", nargs="+", type=str.upper)
    f.add_argument("--out", type=Path, default=Path("my-fit.json"))
    f.set_defaults(run=fit)
    r = sub.add_parser("rows", help="write the rows a pretrained model reads")
    r.add_argument("set", type=str.upper)
    r.add_argument("--since", type=dt.date.fromisoformat, help="first draft date (default: all drafts)")
    r.add_argument("--out", type=Path, help="folder to write (default: <SET>-in)")
    r.set_defaults(run=write_rows)
    c = sub.add_parser("check", help="run a pretrained model's image and check its answers")
    c.add_argument("image")
    c.add_argument("--set", type=str.upper, required=True)
    c.add_argument("--since", type=dt.date.fromisoformat, help="first draft date (default: all drafts)")
    c.add_argument("--rows", type=int, default=500, help="how many drafts to run, 0 for all (default: 500)")
    c.add_argument("--out", type=Path, help="keep the answers in this .jsonl, for `draftbench test`")
    c.add_argument("--runtime", help="a Docker runtime to sandbox it with, such as runsc")
    c.set_defaults(run=check_image)
    args = p.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError) as e:
        sys.exit(str(e))
