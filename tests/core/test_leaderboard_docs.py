"""Keep the v1 summaries aligned with the published standings and ratings."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _table(markdown: str, header: str) -> list[list[str]]:
    lines = iter(markdown.splitlines())
    next(line for line in lines if line.startswith(header))
    next(lines)  # Markdown column alignment
    rows = []
    for line in lines:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


@pytest.mark.parametrize("document", ["README.md", "docs/README.zh-CN.md", "docs/pypi.md"])
def test_v1_standings_and_elo_match_leaderboard(document):
    board = (ROOT / "docs/leaderboard.md").read_text(encoding="utf-8")
    standings = _table(board, "| Model | Events passed |")
    ratings = {row[0]: row for row in _table(board, "| Model | Elo (0–100%) |")}
    assert len(standings) == len(ratings) == 7

    summary = (ROOT / document).read_text(encoding="utf-8")
    header = "| 模型 | 通过 |" if document.endswith("zh-CN.md") else "| Model | Passed |"
    rows = _table(summary, header)
    assert [row[:-1] for row in rows] == [row + [ratings[row[0]][1]] for row in standings]
    for row in rows:
        # Replay labels may be translated. The target or missing link must match.
        assert row[-1].partition("](")[-1] == ratings[row[0]][-1].partition("](")[-1]
