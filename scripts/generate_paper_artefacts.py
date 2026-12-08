"""CLI generating all final publication figures and Markdown tables from saved JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.reporting.paper_artefacts import (
    generate_curriculum_learning_figure,
    generate_frozen_comparison_figure,
    generate_markdown_tables,
    generate_quantization_figure,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures and tables")
    parser.add_argument("--curriculum-manifests", nargs="+", required=True)
    parser.add_argument("--direct-manifest", default=None)
    parser.add_argument("--frozen-eval", required=True)
    parser.add_argument("--export-report", required=True)
    parser.add_argument("--quant-closed-loop", required=True)
    parser.add_argument("--cosim-report", default=None)
    parser.add_argument("--fig-dir", default="reports/figures")
    parser.add_argument("--tables-out", default="reports/tables/results_tables.md")
    args = parser.parse_args()

    curr = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.curriculum_manifests]
    direct = json.loads(Path(args.direct_manifest).read_text(encoding="utf-8")) if args.direct_manifest else None
    frozen = json.loads(Path(args.frozen_eval).read_text(encoding="utf-8"))
    exp = json.loads(Path(args.export_report).read_text(encoding="utf-8"))
    qcl = json.loads(Path(args.quant_closed_loop).read_text(encoding="utf-8"))
    cosim = json.loads(Path(args.cosim_report).read_text(encoding="utf-8")) if args.cosim_report else None

    fig_dir = Path(args.fig_dir)
    f1 = generate_curriculum_learning_figure(curr, direct, fig_dir / "fig1_curriculum_learning.png")
    f2 = generate_frozen_comparison_figure(frozen, fig_dir / "fig2_frozen_comparison.png")
    f3 = generate_quantization_figure(exp, qcl, fig_dir / "fig3_quantization_parity.png")
    t1 = generate_markdown_tables(frozen, qcl, exp, cosim, args.tables_out)
    print(f"Generated: {f1}, {f2}, {f3}, {t1}")


if __name__ == "__main__":
    main()
