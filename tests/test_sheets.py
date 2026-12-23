from draftbench.sheets import letter, read_tier_list


def test_letters():
    assert [letter(g) for g in ("a+", "B2", "B5", "C9", "SB", "tbd")] == ["A+", "B+", "B", "C-", "F", None]


def test_read_tier_list(tmp_path):
    path = tmp_path / "list.csv"
    path.write_text("Name,Tier\nRed One,A+\nRelic,F\nGreen One,\n")
    assert read_tier_list(path) == {"Red One": 12, "Relic": 0}
