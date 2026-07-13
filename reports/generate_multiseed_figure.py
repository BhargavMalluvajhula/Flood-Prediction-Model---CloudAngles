"""Create the report's multi-seed F1 figure from the committed result JSON."""

from pathlib import Path
import json

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "qml_pipeline" / "results" / "seed_results.json"
OUTPUT = Path(__file__).with_name("multiseed_f1_comparison.pdf")


def draw_label(pdf, text, x, y, width, color=colors.HexColor("#172554")):
    """Draw a centred, non-overlapping value label just above a bar."""
    font_size = 8
    pdf.setFont("Helvetica-Bold", font_size)
    pdf.setFillColor(color)
    label_width = stringWidth(text, "Helvetica-Bold", font_size)
    pdf.drawString(x + (width - label_width) / 2, y + 5, text)


def main():
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    seeds = [str(seed) for seed in data["seeds"]]
    results = data["results"]

    width, height = landscape((595.28, 419.53))  # A5 landscape in points
    pdf = canvas.Canvas(str(OUTPUT), pagesize=(width, height))
    pdf.setTitle("CloudAngles multi-seed F1 comparison")

    navy = colors.HexColor("#172554")
    qml = colors.HexColor("#7c3aed")
    classical = colors.HexColor("#0f766e")
    grid = colors.HexColor("#cbd5e1")
    muted = colors.HexColor("#475569")

    pdf.setFillColor(navy)
    pdf.setFont("Helvetica-Bold", 17)
    pdf.drawString(42, height - 38, "Multi-seed chronological-holdout F1")
    pdf.setFillColor(muted)
    pdf.setFont("Helvetica", 9)
    pdf.drawString(42, height - 53, "Five fixed seeds; 100 epochs per model; threshold = 0.30")

    left, bottom = 54, 84
    chart_width, chart_height = width - 100, height - 180
    for tick in range(0, 11, 2):
        value = tick / 10
        y = bottom + value * chart_height
        pdf.setStrokeColor(grid)
        pdf.setLineWidth(0.5)
        pdf.line(left, y, left + chart_width, y)
        pdf.setFillColor(muted)
        pdf.setFont("Helvetica", 8)
        pdf.drawRightString(left - 8, y - 3, f"{value:.1f}")

    pdf.setStrokeColor(navy)
    pdf.setLineWidth(1)
    pdf.line(left, bottom, left + chart_width, bottom)
    pdf.line(left, bottom, left, bottom + chart_height)

    group_width = chart_width / len(seeds)
    bar_width = 25
    for i, seed in enumerate(seeds):
        centre = left + group_width * (i + 0.5)
        qml_f1 = results[seed]["qml"]["f1"]
        cls_f1 = results[seed]["classical"]["f1"]
        for x, score, fill, label in (
            (centre - bar_width - 3, qml_f1, qml, f"{qml_f1:.3f}"),
            (centre + 3, cls_f1, classical, f"{cls_f1:.3f}"),
        ):
            bar_height = score * chart_height
            pdf.setFillColor(fill)
            pdf.rect(x, bottom, bar_width, bar_height, stroke=0, fill=1)
            draw_label(pdf, label, x, bottom + bar_height, bar_width)
        pdf.setFillColor(navy)
        pdf.setFont("Helvetica-Bold", 9)
        pdf.drawCentredString(centre, bottom - 16, f"Seed {seed}")

    legend_y = height - 82
    for x, fill, label in ((42, qml, "MerLin QML"), (150, classical, "Classical MLP")):
        pdf.setFillColor(fill)
        pdf.rect(x, legend_y - 3, 10, 10, stroke=0, fill=1)
        pdf.setFillColor(navy)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(x + 15, legend_y - 1, label)

    summary = data["summary"]
    pdf.setFillColor(colors.HexColor("#eff6ff"))
    pdf.setStrokeColor(colors.HexColor("#93c5fd"))
    pdf.roundRect(42, 28, width - 84, 34, 5, stroke=1, fill=1)
    pdf.setFillColor(navy)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawCentredString(
        width / 2,
        48,
        "Mean F1: QML %.4f +/- %.4f; Classical %.4f +/- %.4f; QML wins 2 of 5 seeds"
        % (summary["qml_f1_mean"], summary["qml_f1_std"], summary["cls_f1_mean"], summary["cls_f1_std"]),
    )
    pdf.save()


if __name__ == "__main__":
    main()
