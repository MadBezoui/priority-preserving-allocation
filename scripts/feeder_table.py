"""Summary numbers and LaTeX table for the feeder-tree experiment."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/extensions"


def main():
    r = pd.read_csv(R / "feeder_tree.csv")
    e = pd.read_csv(R / "feeder_tree_epochs.csv")
    m = r.groupby(["rule", "alpha"]).mean(numeric_only=True)
    tree = r[r.rule == "tree"].pivot(index="block", columns="alpha", values=["V", "Q"])
    summary = {"budgets_differ_fraction": float(e.budgets_differ.mean()),
               "blocks_with_difference": int((e.groupby("block").budgets_differ.mean() > 0).sum()),
               "both_tiers_partial_fraction": float((e.partial_tiers >= 2).mean()),
               "qp_residual_max": float(r.qp_residual_max.max()), "gains": {}}
    for a in (0.5, 0.25, 0.1):
        red = 1 - tree["V"][a] / tree["V"][1.0]
        summary["gains"][str(a)] = {"movement_reduction_mean": float(red.mean()),
                                    "movement_reduction_min": float(red.min()),
                                    "movement_reduction_max": float(red.max()),
                                    "shortfall_increase": float(tree["Q"][a].mean() / tree["Q"][1.0].mean() - 1)}
    summary["rules"] = {f"{k[0]}:{k[1]:g}": v for k, v in m.drop(columns="block").to_dict(orient="index").items()}
    (R / "feeder_tree_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    rows = [("tree", 1.0, "Tree face, exact"), ("tree", 0.25, "Tree face, feedback"),
            ("root", 1.0, "Root face and curtailment, exact"), ("root", 0.25, "Root face and curtailment, feedback"),
            ("budgets", 1.0, "Tree totals only, exact"), ("budgets", 0.25, "Tree totals only, feedback")]
    lines = [r"\begin{tabular}{lrrrrr}\toprule",
             r"Rule & $V$ & $\overline Q$ & Short of $F^{\mathcal T}$ (\%) & Unused (\%) & Over a rating (\%)\\\midrule"]
    for rule, a, name in rows:
        z = m.loc[(rule, a)]
        lines.append(f"{name} & {z.V:.4f} & {z.Q:.4f} & {100 * z.deficit_any_obs:.1f} & "
                     f"{100 * z.unused_capacity:.2f} & {100 * z.excess_obs:.1f}\\\\")
    lines.append(r"\bottomrule\end{tabular}")
    (R / "table_feeder.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({k: v for k, v in summary.items() if k != "rules"}, indent=1))


if __name__ == "__main__":
    main()
