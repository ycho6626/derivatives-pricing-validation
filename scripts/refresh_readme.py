"""Regenerate the README's result tables, refusing to write if a validation check fails."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from pricing.__main__ import main


def tables(text):
    """Markdown tables keyed by their first header cell."""
    result = {}
    for block in text.split('\n\n'):
        if block.startswith('|'):
            result[block.split('|')[1].strip()] = block
    return result


def refresh() -> None:
    output = StringIO()
    with redirect_stdout(output):
        status = main()
    if status:
        print(output.getvalue())
        raise SystemExit('Validation failed; README was not modified')
    path = Path(__file__).resolve().parents[1]/'README.md'
    original = path.read_text()
    old, new = tables(original), tables(output.getvalue())
    for name in ('Method', 'Paths', 'Grid', 'Atoms per marginal', 'Dual portfolio per straddle'):
        original = original.replace(old[name], new[name], 1)
    path.write_text(original)
    print(output.getvalue().splitlines()[-1])
    print(path)


if __name__ == '__main__':
    refresh()
