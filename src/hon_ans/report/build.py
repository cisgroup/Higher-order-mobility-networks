"""Assemble every table and figure from the stored result files."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from hon_ans.config import DEFAULT_FIGURE_DIR, DEFAULT_RESULTS_DIR
from hon_ans.report.collect import collect_all


def build_report(
    results_dir: Path | None = None,
    out_dir: Path | None = None,
    datasets: Iterable[str] | None = None,
    figures: bool = True,
) -> dict[str, object]:
    results_dir = Path(results_dir) if results_dir else DEFAULT_RESULTS_DIR
    out_dir = Path(out_dir) if out_dir else DEFAULT_FIGURE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = collect_all(results_dir, datasets)
    for name, frame in frames.items():
        if not frame.empty:
            frame.to_csv(out_dir / f"data_{name}.csv", index=False)

    from hon_ans.report.tables import build_tables

    tables = build_tables(frames, out_dir)
    written_figures: list[Path] = []
    if figures:
        try:
            from hon_ans.report.figures import build_figures

            written_figures = build_figures(frames, out_dir)
        except ImportError as exc:
            print(f"figures skipped: {exc}")

    n_rows = {k: len(v) for k, v in frames.items()}
    print(f"collected rows: {n_rows}")
    print(f"tables written to {out_dir}")
    if written_figures:
        print(f"figures written: {len(written_figures)}")
    return {"frames": frames, "tables": tables, "figures": written_figures}
