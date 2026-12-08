"""Generate 3 clearly synthetic example document images using PIL."""

from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
PAGE_SIZE = (754, 1000)


def _load_font(names: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    search_dirs = [
        Path(r"C:\Windows\Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
    ]
    for name in names:
        for base in search_dirs:
            candidate = base / name
            if candidate.exists():
                return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _new_page() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", PAGE_SIZE, color=(252, 252, 250))
    return img, ImageDraw.Draw(img)


def generate_letter(out_path: Path) -> None:
    img, draw = _new_page()
    font_header = _load_font(("arialbd.ttf", "DejaVuSans-Bold.ttf"), 22)
    font_sub = _load_font(("arial.ttf", "DejaVuSans.ttf"), 14)
    font_body = _load_font(("times.ttf", "DejaVuSerif.ttf", "arial.ttf"), 17)

    draw.text((72, 62), "NORTHWIND PAPER SUPPLY CO.", fill=(20, 20, 20), font=font_header)
    draw.text(
        (72, 94),
        "480 Harbor Industrial Parkway, Portland, OR 97210  |  (503) 555-0148",
        fill=(70, 70, 70),
        font=font_sub,
    )
    draw.line([(72, 122), (682, 122)], fill=(40, 40, 40), width=2)

    y = 165
    lines_top = [
        "October 14, 2026",
        "",
        "Ms. Carla Alvarez",
        "Director of Purchasing",
        "Harborview Retail Group",
        "1205 Elliott Avenue West",
        "Seattle, WA 98119",
        "",
        "Subject: Revised Quarterly Delivery Schedule — Account #NR-4410",
        "",
        "Dear Ms. Alvarez,",
    ]
    for line in lines_top:
        if line:
            draw.text((72, y), line, fill=(25, 25, 25), font=font_body)
        y += 24

    paragraphs = [
        (
            "Thank you for your letter confirming the updated pallet quantities for your "
            "Pacific Northwest distribution centers. Effective November 1, 2026, our "
            "Portland warehouse will consolidate shipments on Tuesdays and Fridays so that "
            "each branch receives full carton counts without split backorders."
        ),
        (
            "Enclosed you will find the signed routing addendum reflecting the agreed-upon "
            "freight allowance and two-day transit guarantee. Please review Section 3 "
            "regarding holiday receiving hours and let our dispatch desk know by October 25 "
            "if any dock gate codes have changed."
        ),
        (
            "We appreciate Harborview Retail Group's continued partnership over the past "
            "five years and look forward to supporting your fourth-quarter inventory cycle."
        ),
    ]
    y += 14
    for para in paragraphs:
        for wrapped in textwrap.wrap(para, width=68):
            draw.text((72, y), wrapped, fill=(25, 25, 25), font=font_body)
            y += 25
        y += 16

    y += 18
    for sig in (
        "Sincerely,",
        "",
        "",
        "Martin Halvorsen",
        "Regional Operations Coordinator",
        "Northwind Paper Supply Co.",
    ):
        if sig:
            draw.text((72, y), sig, fill=(25, 25, 25), font=font_body)
        y += 24

    img.save(out_path, format="PNG")


def generate_invoice(out_path: Path) -> None:
    img, draw = _new_page()
    font_title = _load_font(("arialbd.ttf", "DejaVuSans-Bold.ttf"), 30)
    font_bold = _load_font(("arialbd.ttf", "DejaVuSans-Bold.ttf"), 16)
    font_reg = _load_font(("arial.ttf", "DejaVuSans.ttf"), 15)

    draw.text((64, 58), "INVOICE", fill=(15, 15, 15), font=font_title)
    draw.text((445, 62), "Invoice No: INV-2026-0418", fill=(20, 20, 20), font=font_bold)
    draw.text((445, 86), "Invoice Date: November 3, 2026", fill=(40, 40, 40), font=font_reg)
    draw.text((445, 108), "Due Date: December 3, 2026", fill=(40, 40, 40), font=font_reg)
    draw.text((445, 130), "PO Number: PO-88291", fill=(40, 40, 40), font=font_reg)

    draw.line([(64, 165), (690, 165)], fill=(30, 30, 30), width=2)

    draw.text((64, 185), "REMIT TO:", fill=(20, 20, 20), font=font_bold)
    draw.text((64, 210), "Summit Office Equipment Inc.", fill=(30, 30, 30), font=font_reg)
    draw.text((64, 232), "742 Cedar Street, Suite 300", fill=(30, 30, 30), font=font_reg)
    draw.text((64, 254), "Denver, CO 80203", fill=(30, 30, 30), font=font_reg)

    draw.text((400, 185), "BILL TO:", fill=(20, 20, 20), font=font_bold)
    draw.text((400, 210), "Bayside Logistics LLC", fill=(30, 30, 30), font=font_reg)
    draw.text((400, 232), "Attn: Accounts Payable", fill=(30, 30, 30), font=font_reg)
    draw.text((400, 254), "915 Bayfront Blvd, Oakland, CA 94607", fill=(30, 30, 30), font=font_reg)

    # Table header
    y = 325
    draw.rectangle([(64, y), (690, y + 34)], outline=(30, 30, 30), fill=(235, 237, 240), width=1)
    draw.text((76, y + 8), "Item Description", fill=(15, 15, 15), font=font_bold)
    draw.text((385, y + 8), "Qty", fill=(15, 15, 15), font=font_bold)
    draw.text((465, y + 8), "Unit Price", fill=(15, 15, 15), font=font_bold)
    draw.text((590, y + 8), "Line Total", fill=(15, 15, 15), font=font_bold)

    items = [
        ("Thermal Barcode Label Rolls (Case of 12)", "10", "$84.00", "$840.00"),
        ("Ergonomic Task Chair - Slate Mesh", "4", "$265.00", "$1,060.00"),
        ("Heavy-Duty Carton Tape (36-Pack)", "6", "$45.00", "$270.00"),
        ("Laser Toner Cartridge High-Yield Black", "3", "$130.00", "$390.00"),
        ("Standard Freight & Handling", "1", "$95.00", "$95.00"),
    ]
    y += 34
    for desc, qty, unit_p, total_p in items:
        draw.rectangle([(64, y), (690, y + 40)], outline=(160, 160, 160), width=1)
        draw.text((76, y + 11), desc, fill=(25, 25, 25), font=font_reg)
        draw.text((390, y + 11), qty, fill=(25, 25, 25), font=font_reg)
        draw.text((470, y + 11), unit_p, fill=(25, 25, 25), font=font_reg)
        draw.text((590, y + 11), total_p, fill=(25, 25, 25), font=font_reg)
        y += 40

    y += 28
    draw.text((445, y), "Subtotal:", fill=(30, 30, 30), font=font_bold)
    draw.text((590, y), "$2,655.00", fill=(30, 30, 30), font=font_reg)
    y += 28
    draw.text((445, y), "Sales Tax (8.0%):", fill=(30, 30, 30), font=font_bold)
    draw.text((590, y), "$212.40", fill=(30, 30, 30), font=font_reg)
    y += 10
    draw.line([(445, y + 22), (690, y + 22)], fill=(20, 20, 20), width=2)
    y += 32
    draw.text((445, y), "TOTAL AMOUNT DUE:", fill=(10, 10, 10), font=font_bold)
    draw.text((590, y), "$2,867.40", fill=(10, 10, 10), font=font_bold)

    y += 80
    draw.text((64, y), "PAYMENT TERMS: Net 30 Days", fill=(30, 30, 30), font=font_bold)
    draw.text(
        (64, y + 26),
        "Please reference Invoice No. INV-2026-0418 on all check or ACH remittances.",
        fill=(60, 60, 60),
        font=font_reg,
    )

    img.save(out_path, format="PNG")


def generate_resume(out_path: Path) -> None:
    img, draw = _new_page()
    font_name = _load_font(("arialbd.ttf", "DejaVuSans-Bold.ttf"), 28)
    font_section = _load_font(("arialbd.ttf", "DejaVuSans-Bold.ttf"), 17)
    font_bold = _load_font(("arialbd.ttf", "DejaVuSans-Bold.ttf"), 15)
    font_reg = _load_font(("arial.ttf", "DejaVuSans.ttf"), 15)

    draw.text((64, 52), "ELENA KOWALSKI", fill=(15, 15, 15), font=font_name)
    draw.text(
        (64, 90),
        "Minneapolis, MN  |  elena.kowalski@example.org  |  (612) 555-0193",
        fill=(60, 60, 60),
        font=font_reg,
    )
    draw.line([(64, 118), (690, 118)], fill=(30, 30, 30), width=2)

    y = 140
    sections = [
        (
            "PROFESSIONAL SUMMARY",
            [
                (
                    "Data and machine learning engineer with 5 years of experience building "
                    "document processing pipelines, calibrated tabular models, and batch "
                    "quality monitoring systems in Python."
                ),
            ],
        ),
        (
            "WORK EXPERIENCE",
            [
                "Senior Data Engineer — Redwing Health Systems (2023 – Present)",
                "• Built automated intake classification reducing manual claim triage volume by 34%.",
                "• Implemented daily schema validation checks across 120,000 incoming records/week.",
                "• Migrated legacy batch ETL scripts to reproducible DuckDB and Parquet workflows.",
                "",
                "Data Analyst — Prairie Grain Cooperative (2021 – 2023)",
                "• Developed freight cost forecasting models improving quarterly budget variance.",
                "• Maintained SQL reporting tables and automated exception alerts for ops teams.",
            ],
        ),
        (
            "EDUCATION",
            [
                "B.S. in Computer Science, University of Minnesota (2017 – 2021)",
                "Coursework: Probability & Statistics, Databases, Machine Learning, Operating Systems.",
            ],
        ),
        (
            "TECHNICAL SKILLS",
            [
                "Languages: Python, SQL, Bash",
                "Libraries: scikit-learn, PyTorch, pandas, PyArrow, DuckDB, FastAPI, pytest",
                "Tools: Docker, GitHub Actions, Tesseract OCR, Linux",
            ],
        ),
    ]

    for heading, body_lines in sections:
        draw.text((64, y), heading, fill=(20, 20, 20), font=font_section)
        draw.line([(64, y + 23), (690, y + 23)], fill=(140, 140, 140), width=1)
        y += 34
        for entry in body_lines:
            if not entry:
                y += 10
                continue
            font_to_use = font_bold if "—" in entry or entry.startswith("B.S.") else font_reg
            for wrapped in textwrap.wrap(entry, width=78):
                draw.text((64, y), wrapped, fill=(30, 30, 30), font=font_to_use)
                y += 22
            y += 4
        y += 16

    img.save(out_path, format="PNG")


def main() -> None:
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    generate_letter(EXAMPLES_DIR / "synthetic_letter.png")
    generate_invoice(EXAMPLES_DIR / "synthetic_invoice.png")
    generate_resume(EXAMPLES_DIR / "synthetic_resume.png")
    print(f"Generated synthetic examples in {EXAMPLES_DIR}")


if __name__ == "__main__":
    main()
