"""Small publication-table and distribution-plot exports from validated results."""

from pathlib import Path

from graph2vision.evaluation.judge import METRICS
from graph2vision.utils.io import atomic_text
from graph2vision.evaluation.metrics import aggregate, identity


def markdown_report(report):
    model = report["judge"]["actual_model"]
    lines = [f"# Graph-to-Vision results — judge: {model}", "",
             f"Round: `{report['judge']['round_id']}`", ""]
    if "conditions" in report:
        lines += ["| Condition | Items | GPA | IRA | RCC |", "|---|---:|---:|---:|---:|"]
        for condition, values in report["conditions"].items():
            lines.append("| " + " | ".join([condition, str(values["n_items"])] +
                         [f"{values['metrics'][m]['mean']:.3f}" for m in METRICS]) + " |")
    if "models" in report:
        lines += ["| Model | Items | GPA | IRA | RCC |", "|---|---:|---:|---:|---:|"]
        for model, values in report["models"].items():
            lines.append("| " + " | ".join([model, str(values["n_items"])] +
                         [f"{values['metrics'][m]['mean']:.3f}" for m in METRICS]) + " |")
    if "contrasts" in report:
        lines += ["", "Paired item-level contrasts; Δ = after − before. Holm within dimension.", "",
                  "| Contrast | Metric | n | Δ | 95% CI half-width | p | Holm p | W/T/L |",
                  "|---|---|---:|---:|---:|---:|---:|---|"]
        for name, values in report["contrasts"].items():
            for m, v in values["metrics"].items():
                ci = v['delta_ci95_half']
                lines.append(f"| {name} | {m.upper()} | {v['n']} | {v['delta']:+.3f} | "
                             f"{ci if ci is None else round(ci, 3)} | {v['p_wilcoxon']:.4g} | "
                             f"{v['p_holm']:.4g} | {v['wins']}/{v['ties']}/{v['losses']} |")
    if "seeds" in report:
        lines += ["", "| Metric | Before | After ± seed SD | Δ | Item CI half-width | p |",
                  "|---|---:|---:|---:|---:|---:|"]
        for m, v in report["metrics"].items():
            lines.append(f"| {m.upper()} | {v['before']:.3f} | {v['seed_mean']:.3f} ± "
                         f"{v['seed_sd']:.3f} | {v['delta']:+.3f} | {v['delta_ci95_half']} | "
                         f"{v['p_wilcoxon']:.4g} |")
    return "\n".join(lines) + "\n"


def save_report(path, report):
    atomic_text(path, markdown_report(report))


def plot_distribution(rows, output, condition="full"):
    meta = identity(rows)
    by = aggregate(rows)
    if condition not in by:
        raise ValueError("Unknown condition")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Plot output already exists")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), constrained_layout=True)
    for ax, m in zip(axes, METRICS):
        ax.hist([r[m] for r in by[condition].values()], bins=np.arange(.5, 5.6, 1),
                color="#4b80b5", edgecolor="white")
        ax.set(xlabel=m.upper(), ylabel="Items", xticks=range(1, 6))
    fig.suptitle(f"{condition}; judge: {meta['actual_model']}; n={len(by[condition])}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
