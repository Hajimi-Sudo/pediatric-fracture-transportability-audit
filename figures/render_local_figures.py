from __future__ import annotations

import csv
import html
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiment" / "main" / "amendment_v2_results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


DATASET_LABELS = {
    "internal_test": "GRAZ internal test",
    "fracatlas_known_benchmark": "FracAtlas\nhand benchmark",
    "ortho_secondary": "OrthoFrac-XR\nsecondary check",
}

ARCH_LABELS = {
    "resnet18": "ResNet18",
    "convnext_tiny": "ConvNeXt-Tiny",
}


def read_aggregate() -> list[dict[str, str]]:
    path = RESULTS / "aggregate_metrics.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(x: str | float, digits: int = 3) -> str:
    return f"{float(x):.{digits}f}"


def svg_text(x: float, y: float, text: str, size: int = 13, anchor: str = "middle", weight: str = "400") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
        f'fill="#1f2937">{html.escape(text)}</text>'
    )


def svg_multiline(x: float, y: float, text: str, size: int = 13, anchor: str = "middle", line_h: int = 15) -> str:
    lines = text.split("\n")
    parts = []
    for i, line in enumerate(lines):
        parts.append(svg_text(x, y + i * line_h, line, size=size, anchor=anchor))
    return "\n".join(parts)


def save_svg(name: str, width: int, height: int, body: str) -> None:
    out = FIG_DIR / name
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
{body}
</svg>
'''
    out.write_text(svg, encoding="utf-8")
    print(out)


def render_study_design() -> None:
    width, height = 1040, 560
    parts: list[str] = []
    parts.append(svg_text(520, 42, "Study design and evidence boundary", 22, weight="700"))
    parts.append(svg_text(520, 70, "Only GRAZPEDWRI-DX was used for model, threshold, and confidence-rule selection", 14))

    boxes = [
        (70, 130, 240, 130, "GRAZPEDWRI-DX", "Pediatric wrist radiographs\npatient-level split\ndevelopment source"),
        (400, 110, 240, 90, "Training + validation", "ResNet18 and ConvNeXt-Tiny\n5 fixed seeds"),
        (400, 250, 240, 90, "Internal test", "Frozen evaluation\nGRAZ held-out patients"),
        (730, 105, 240, 105, "FracAtlas", "Hand radiographs\ndomain-shifted benchmark\nnot pediatric-wrist matched"),
        (730, 260, 240, 105, "OrthoFrac-XR", "Wrist/forearm subset\nlimited secondary check\nimage-level uncertainty"),
    ]
    for x, y, w, h, title, desc in boxes:
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="#eef2ff" stroke="#4f46e5" stroke-width="2"/>')
        parts.append(svg_text(x + w / 2, y + 32, title, 16, weight="700"))
        parts.append(svg_multiline(x + w / 2, y + 58, desc, 13))

    arrows = [
        (310, 195, 400, 155),
        (520, 200, 520, 250),
        (640, 155, 730, 155),
        (640, 295, 730, 312),
    ]
    for x1, y1, x2, y2 in arrows:
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#334155" stroke-width="2" marker-end="url(#arrow)"/>')

    parts.append('''<defs>
<marker id="arrow" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto" markerUnits="strokeWidth">
<path d="M0,0 L0,6 L9,3 z" fill="#334155"/>
</marker>
</defs>''')

    parts.append(f'<rect x="145" y="420" width="750" height="70" rx="16" fill="#fff7ed" stroke="#f97316" stroke-width="2"/>')
    parts.append(svg_text(520, 450, "Evidence boundary", 16, weight="700"))
    parts.append(svg_text(520, 475, "Cross-dataset reliability audit; no clinical deployment claim and no pediatric radiologist reader comparison", 14))
    save_svg("figure1_study_design.svg", width, height, "\n".join(parts))


def render_performance() -> None:
    rows = [r for r in read_aggregate() if r["dataset"] in DATASET_LABELS]
    width, height = 1060, 620
    margin_l, margin_t, plot_w, plot_h = 105, 95, 860, 390
    parts: list[str] = []
    parts.append(svg_text(530, 38, "Cross-dataset discrimination and calibration", 22, weight="700"))
    parts.append(svg_text(530, 64, "Bars show mean across five fixed seeds; whiskers show standard deviation", 14))

    # Axes
    parts.append(f'<line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{margin_l + plot_w}" y2="{margin_t + plot_h}" stroke="#111827" stroke-width="1.5"/>')
    parts.append(f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#111827" stroke-width="1.5"/>')
    for tick in [0, 0.25, 0.5, 0.75, 1.0]:
        y = margin_t + plot_h - tick * plot_h
        parts.append(f'<line x1="{margin_l-6}" y1="{y}" x2="{margin_l}" y2="{y}" stroke="#111827" stroke-width="1"/>')
        parts.append(svg_text(margin_l - 14, y + 5, f"{tick:.2f}", 12, anchor="end"))
        parts.append(f'<line x1="{margin_l}" y1="{y}" x2="{margin_l + plot_w}" y2="{y}" stroke="#e5e7eb" stroke-width="1"/>')
    parts.append(svg_text(30, 290, "AUROC", 14, anchor="middle", weight="700"))

    colors = {"resnet18": "#2563eb", "convnext_tiny": "#dc2626"}
    datasets = ["internal_test", "fracatlas_known_benchmark", "ortho_secondary"]
    archs = ["resnet18", "convnext_tiny"]
    group_w = plot_w / len(datasets)
    bar_w = 58
    rowmap = {(r["architecture"], r["dataset"]): r for r in rows}
    for i, ds in enumerate(datasets):
        center = margin_l + group_w * (i + 0.5)
        parts.append(svg_multiline(center, margin_t + plot_h + 30, DATASET_LABELS[ds], 13))
        for j, arch in enumerate(archs):
            r = rowmap[(arch, ds)]
            mean = float(r["auroc_mean"])
            sd = float(r["auroc_std"])
            x = center + (j - 0.5) * (bar_w + 12)
            y = margin_t + plot_h - mean * plot_h
            h = mean * plot_h
            parts.append(f'<rect x="{x - bar_w/2}" y="{y}" width="{bar_w}" height="{h}" fill="{colors[arch]}" opacity="0.88"/>')
            y_sd1 = margin_t + plot_h - min(1.0, mean + sd) * plot_h
            y_sd2 = margin_t + plot_h - max(0.0, mean - sd) * plot_h
            parts.append(f'<line x1="{x}" y1="{y_sd1}" x2="{x}" y2="{y_sd2}" stroke="#111827" stroke-width="2"/>')
            parts.append(f'<line x1="{x-12}" y1="{y_sd1}" x2="{x+12}" y2="{y_sd1}" stroke="#111827" stroke-width="2"/>')
            parts.append(f'<line x1="{x-12}" y1="{y_sd2}" x2="{x+12}" y2="{y_sd2}" stroke="#111827" stroke-width="2"/>')
            parts.append(svg_text(x, y - 8, fmt(mean), 12))

    parts.append(f'<rect x="700" y="95" width="235" height="58" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append(f'<rect x="718" y="112" width="20" height="14" fill="{colors["resnet18"]}"/>')
    parts.append(svg_text(748, 124, ARCH_LABELS["resnet18"], 13, anchor="start"))
    parts.append(f'<rect x="718" y="134" width="20" height="14" fill="{colors["convnext_tiny"]}"/>')
    parts.append(svg_text(748, 146, ARCH_LABELS["convnext_tiny"], 13, anchor="start"))
    save_svg("figure3_cross_dataset_auroc.svg", width, height, "\n".join(parts))


def render_operating_points() -> None:
    rows = [r for r in read_aggregate() if r["dataset"] in DATASET_LABELS]
    width, height = 1080, 660
    parts: list[str] = []
    parts.append(svg_text(540, 38, "Validation-derived operating points under dataset shift", 22, weight="700"))
    parts.append(svg_text(540, 64, "Sensitivity and specificity at thresholds fixed on GRAZ validation", 14))

    colors = {"sensitivity": "#059669", "specificity": "#7c3aed"}
    panels = [
        ("resnet18", 80, 100, 420, 410),
        ("convnext_tiny", 580, 100, 420, 410),
    ]
    datasets = ["internal_test", "fracatlas_known_benchmark", "ortho_secondary"]
    rowmap = {(r["architecture"], r["dataset"]): r for r in rows}
    for arch, x0, y0, w, h in panels:
        parts.append(svg_text(x0 + w / 2, y0 - 18, ARCH_LABELS[arch], 17, weight="700"))
        parts.append(f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="#111827" stroke-width="1.5"/>')
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}" stroke="#111827" stroke-width="1.5"/>')
        for tick in [0, 0.25, 0.5, 0.75, 1.0]:
            y = y0 + h - tick * h
            parts.append(f'<line x1="{x0-6}" y1="{y}" x2="{x0}" y2="{y}" stroke="#111827" stroke-width="1"/>')
            parts.append(svg_text(x0 - 12, y + 5, f"{tick:.2f}", 11, anchor="end"))
            parts.append(f'<line x1="{x0}" y1="{y}" x2="{x0+w}" y2="{y}" stroke="#e5e7eb" stroke-width="1"/>')
        group_w = w / len(datasets)
        bar_w = 42
        for i, ds in enumerate(datasets):
            center = x0 + group_w * (i + 0.5)
            parts.append(svg_multiline(center, y0 + h + 26, DATASET_LABELS[ds], 11))
            r = rowmap[(arch, ds)]
            for j, metric in enumerate(["sensitivity", "specificity"]):
                mean = float(r[f"{metric}_mean"])
                x = center + (j - 0.5) * (bar_w + 8)
                y = y0 + h - mean * h
                parts.append(f'<rect x="{x-bar_w/2}" y="{y}" width="{bar_w}" height="{mean*h}" fill="{colors[metric]}" opacity="0.88"/>')
                parts.append(svg_text(x, y - 7, fmt(mean, 2), 10))
    parts.append(f'<rect x="390" y="580" width="300" height="46" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append(f'<rect x="415" y="596" width="20" height="13" fill="{colors["sensitivity"]}"/>')
    parts.append(svg_text(445, 607, "Sensitivity", 13, anchor="start"))
    parts.append(f'<rect x="545" y="596" width="20" height="13" fill="{colors["specificity"]}"/>')
    parts.append(svg_text(575, 607, "Specificity", 13, anchor="start"))
    save_svg("figure3b_operating_points.svg", width, height, "\n".join(parts))


def main() -> None:
    render_study_design()
    render_performance()
    render_operating_points()


if __name__ == "__main__":
    main()
