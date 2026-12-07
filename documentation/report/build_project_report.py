"""Build the formatted EduPredict AI B.Tech Major Project Report (.docx)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parents[2]
ASSETS_DIR = BASE_DIR / "assets"
DIAGRAMS_DIR = BASE_DIR / "documentation" / "diagrams"
SCREENSHOTS_DIR = BASE_DIR / "documentation" / "screenshots"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
JECRC_LOGO_PATH = ASSETS_DIR / "jecrc_logo.png"
OUTPUT_DOCX = Path(__file__).resolve().parent / "EduPredict_AI_Major_Project_Report.docx"

ABSTRACT_TEXT = (
    "Higher-education institutions increasingly rely on Learning Management Systems and "
    "Virtual Learning Environments (VLEs), yet identifying academically at-risk students "
    "early enough for effective intervention remains challenging. This project presents "
    "EduPredict AI, an explainable machine learning-based decision-support application "
    "built using the Open University Learning Analytics Dataset (OULAD) across 32,593 "
    "student enrollments. To prevent target leakage, the pipeline enforces a strict "
    "Day-90 temporal cutoff, excludes student identifiers and post-outcome withdrawal "
    "timestamps, and fits preprocessing exclusively on chronological training cohorts "
    "(2013B–2014B, n=21,333) before evaluating on the unseen 2014J cohort (n=11,260). "
    "Three imbalance-aware classifiers—Logistic Regression, Random Forest, and Gradient "
    "Boosting—are benchmarked via 5-fold Stratified Cross-Validation and holdout testing. "
    "Random Forest achieves the highest Macro F1-score (0.5717) and Weighted F1-score "
    "(0.6160), while Gradient Boosting attains the highest Balanced Accuracy (0.5943). "
    "Exact TreeSHAP explanations clarify global and individual prediction drivers without "
    "implying causation. Delivered through a modular Streamlit dashboard backed by SQLite "
    "persistence, CSV/PDF report exports, and 46 automated pytest checks, EduPredict AI "
    "supports transparent early academic risk screening."
)

ABSTRACT_KEYWORDS = (
    "Keywords: Educational Data Mining, Learning Analytics, OULAD, Early Warning System, "
    "Random Forest, SHAP Explainable AI, Academic Risk Stratification, Streamlit."
)


def _set_run_font(
    run: Any,
    size_pt: float = 12.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor | None = None,
    font_name: str = "Times New Roman",
) -> None:
    """Configure typography on a python-docx Run."""
    run.font.name = font_name
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.get_or_add_rFonts()
    r_fonts.set(qn("w:ascii"), font_name)
    r_fonts.set(qn("w:hAnsi"), font_name)
    r_fonts.set(qn("w:cs"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def _set_caption_font(run: Any, size_pt: float = 10.0, bold: bool = True) -> None:
    """Apply Garamond 10 pt Bold per JECRC caption formatting guidelines."""
    _set_run_font(run, size_pt=size_pt, bold=bold, italic=False, font_name="Garamond")


def _configure_section_layout(section: Any) -> None:
    """Apply A4 dimensions and JECRC margin specifications."""
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.left_margin = Inches(1.5)
    section.right_margin = Inches(1.0)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)


def _set_page_numbering(section: Any, fmt: str, start: int = 1) -> None:
    """Configure Word footer PAGE field with Roman ('lowerRoman') or Arabic ('decimal')."""
    sect_pr = section._sectPr
    for existing in sect_pr.findall(qn("w:pgNumType")):
        sect_pr.remove(existing)
    pg_num_type = OxmlElement("w:pgNumType")
    pg_num_type.set(qn("w:fmt"), fmt)
    pg_num_type.set(qn("w:start"), str(start))
    sect_pr.append(pg_num_type)

    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    run_begin = p.add_run()
    _set_run_font(run_begin, size_pt=11)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = p.add_run()
    _set_run_font(run_instr, size_pt=11)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    run_instr._r.append(instr)

    run_sep = p.add_run()
    _set_run_font(run_sep, size_pt=11)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    run_end = p.add_run()
    _set_run_font(run_end, size_pt=11)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


def _add_body(
    doc: Document,
    text: str,
    *,
    bold: bool = False,
    italic: bool = False,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_after: float = 6.0,
) -> Any:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    _set_run_font(run, size_pt=12.0, bold=bold, italic=italic)
    return p


def _add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run(lead)
    _set_run_font(r1, size_pt=12.0, bold=True)
    r2 = p.add_run(body)
    _set_run_font(r2, size_pt=12.0, bold=False)


def _add_heading(doc: Document, text: str, level: int) -> Any:
    """Add Chapter (18pt), Level 1 (16pt), Level 2 (14pt), or Level 3 (12pt) bold heading."""
    sizes = {0: 18.0, 1: 16.0, 2: 14.0, 3: 12.0}
    size = sizes.get(level, 12.0)
    style_level = min(max(level + 1, 1), 4)
    p = doc.add_paragraph(style=f"Heading {style_level}")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 0 else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(12 if level > 0 else 6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    _set_run_font(run, size_pt=size, bold=True, color=RGBColor(15, 23, 42))
    return p


def _add_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[Any]],
    font_size: float = 10.0,
) -> None:
    """Insert a centered styled table with Garamond 10pt Bold centered caption ABOVE."""
    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.line_spacing = 1.15
    cap_p.paragraph_format.space_before = Pt(8)
    cap_p.paragraph_format.space_after = Pt(4)
    cap_p.paragraph_format.keep_with_next = True
    cap_run = cap_p.add_run(caption)
    _set_caption_font(cap_run, size_pt=10.0, bold=True)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row shading
    hdr_cells = table.rows[0].cells
    for idx, h_text in enumerate(headers):
        cell = hdr_cells[idx]
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="0F172A"/>')
        cell._tc.get_or_add_tcPr().append(shading)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(str(h_text))
        _set_run_font(run, size_pt=font_size, bold=True, color=RGBColor(255, 255, 255))

    for r_idx, row_vals in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg_hex = "F8FAFC" if r_idx % 2 == 0 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = cells[c_idx]
            shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg_hex}"/>')
            cell._tc.get_or_add_tcPr().append(shading)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(str(val))
            _set_run_font(run, size_pt=font_size)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def _add_figure(
    doc: Document,
    image_path: Path,
    caption: str,
    width_inches: float = 5.5,
    max_height_inches: float = 6.8,
) -> None:
    """Insert an image constrained to page bounds with caption strictly BELOW."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Required report image missing: {image_path}")

    with Image.open(image_path) as im:
        img_w, img_h = im.size
    projected_h = (img_h / max(img_w, 1)) * width_inches

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    if projected_h > max_height_inches:
        p_img.add_run().add_picture(str(image_path), height=Inches(max_height_inches))
    else:
        p_img.add_run().add_picture(str(image_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.space_after = Pt(8)
    run = p_cap.add_run(caption)
    _set_caption_font(run, size_pt=10.0, bold=True)


def _add_code_block(doc: Document, title: str, code_text: str) -> None:
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(3)
    p_title.paragraph_format.keep_with_next = True
    _set_run_font(p_title.add_run(title), size_pt=12.0, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(code_text.strip())
    run.font.name = "Courier New"
    run.font.size = Pt(9.0)


def _load_real_artifacts() -> dict[str, Any]:
    """Load real metrics, metadata, SHAP importance, and test cases from disk."""
    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    eval_json = json.loads((REPORTS_DIR / "evaluation_results.json").read_text(encoding="utf-8"))
    model_meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    prep_meta = json.loads((PROCESSED_DIR / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    shap_df = pd.read_csv(REPORTS_DIR / "shap_global_importance.csv")
    tc_df = pd.read_csv(REPORTS_DIR / "test_cases.csv")
    return {
        "comp_df": comp_df,
        "eval_json": eval_json,
        "model_meta": model_meta,
        "prep_meta": prep_meta,
        "shap_df": shap_df,
        "tc_df": tc_df,
    }


def build_report() -> Path:
    """Construct the complete formatted DOCX Major Project Report."""
    abstract_words = ABSTRACT_TEXT.split()
    assert 150 <= len(abstract_words) <= 200, (
        f"Abstract must be 150-200 words, got {len(abstract_words)}."
    )

    artifacts = _load_real_artifacts()
    comp_df: pd.DataFrame = artifacts["comp_df"]
    eval_json: dict[str, Any] = artifacts["eval_json"]
    model_meta: dict[str, Any] = artifacts["model_meta"]
    prep_meta: dict[str, Any] = artifacts["prep_meta"]
    shap_df: pd.DataFrame = artifacts["shap_df"]
    tc_df: pd.DataFrame = artifacts["tc_df"]

    doc = Document()

    # Configure base Normal style
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)
    normal_style.paragraph_format.line_spacing = 1.5
    normal_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Section 0: Preliminary pages (Roman numbering, suppressed on cover page)
    sec0 = doc.sections[0]
    _configure_section_layout(sec0)
    sec0.different_first_page_header_footer = True
    _set_page_numbering(sec0, fmt="lowerRoman", start=1)

    # =========================================================================
    # 1. COVER PAGE (JECRC University Sample Format)
    # =========================================================================
    def _center(txt: str, size: float, bold: bool = False, italic: bool = False, space_after: float = 6.0) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(space_after)
        _set_run_font(p.add_run(txt), size_pt=size, bold=bold, italic=italic)

    _center("MAJOR PROJECT REPORT", 18, bold=True, space_after=4)
    _center("on", 12, bold=False, space_after=6)
    _center(
        "“EDUPREDICT AI: AN EXPLAINABLE MACHINE LEARNING-BASED SYSTEM FOR "
        "STUDENT ACADEMIC PERFORMANCE PREDICTION AND RISK ANALYSIS”",
        16,
        bold=True,
        space_after=10,
    )
    _center(
        "Submitted in partial fulfillment of the requirements for the award of the degree of",
        12,
        italic=True,
        space_after=4,
    )
    _center("BACHELOR OF TECHNOLOGY", 14, bold=True, space_after=2)
    _center("in", 12, bold=False, space_after=2)
    _center("COMPUTER SCIENCE AND ENGINEERING", 14, bold=True, space_after=12)

    if JECRC_LOGO_PATH.is_file():
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(4)
        p_logo.paragraph_format.space_after = Pt(12)
        p_logo.add_run().add_picture(str(JECRC_LOGO_PATH), width=Inches(2.7))

    _center("Submitted By:", 12, bold=False, space_after=2)
    _center("Ashish Kumar Sharma (23BCON1755)", 14, bold=True, space_after=10)

    _center("Under the Supervision of", 12, bold=False, space_after=2)
    _center("Vibhav Dadhich", 14, bold=True, space_after=2)
    _center("(Teaching Assistant)", 14, bold=True, space_after=16)

    _center("Department of Computer Science and Engineering", 16, bold=True, space_after=2)
    _center("JECRC University, Jaipur", 16, bold=True, space_after=2)
    _center("Session: 2025–26", 16, bold=True, space_after=0)

    doc.add_page_break()

    # =========================================================================
    # 2. DECLARATION (Sample Format Wording)
    # =========================================================================
    _add_heading(doc, "DECLARATION", level=1)
    p_decl = doc.add_paragraph()
    p_decl.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_decl.paragraph_format.line_spacing = 1.5
    p_decl.paragraph_format.space_after = Pt(12)
    decl_parts = [
        ("I, ", False),
        ("Ashish Kumar Sharma", True),
        (" certify that my major project work embodied in this Report entitled “", False),
        ("EduPredict AI: An Explainable Machine Learning-Based System for Student Academic Performance Prediction and Risk Analysis", True),
        ("” is my own Bonafide work carried out by me under the supervision of ", False),
        ("Vibhav Dadhich", True),
        (" (Guide) at Department of Computer Science & Engineering, ", False),
        ("JECRC University, Jaipur.", True),
        (" The work is original and has not been submitted earlier as a whole or in part for the award of any degree/diploma at this or any other Institution / university in India or abroad.", False),
    ]
    for txt_seg, is_b in decl_parts:
        _set_run_font(p_decl.add_run(txt_seg), size_pt=12.0, bold=is_b)

    _add_body(doc, "\nDate:", align=WD_ALIGN_PARAGRAPH.LEFT, space_after=4.0)
    _add_body(doc, "Place: Jaipur", align=WD_ALIGN_PARAGRAPH.LEFT, space_after=14.0)
    _add_body(
        doc,
        "Signature of Student\nAshish Kumar Sharma\n(Reg. No. 23BCON1755)",
        align=WD_ALIGN_PARAGRAPH.RIGHT,
        space_after=14.0,
    )
    _add_body(doc, "Counter Signature", align=WD_ALIGN_PARAGRAPH.RIGHT, space_after=2.0)
    _add_body(doc, "Guide", align=WD_ALIGN_PARAGRAPH.RIGHT, bold=True, space_after=0.0)

    doc.add_page_break()

    # =========================================================================
    # 3. CERTIFICATE (Sample Format with Guide, HOD, and Dean Signatures)
    # =========================================================================
    _add_heading(doc, "CERTIFICATE", level=1)
    _add_body(
        doc,
        "This is to certify that the Major Project titled “EduPredict AI: An Explainable "
        "Machine Learning-Based System for Student Academic Performance Prediction and "
        "Risk Analysis” has been successfully completed by: Ashish Kumar Sharma, Reg. No. "
        "23BCON1755 under my supervision during VII Semester of B.Tech. (CSE), "
        "JECRC University, Jaipur.",
        space_after=24.0,
    )
    _add_body(
        doc,
        "\n(Project Guide Signature)\n"
        "Name: Vibhav Dadhich\n"
        "Designation: Teaching Assistant",
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_after=22.0,
    )
    _add_body(
        doc,
        "(HOD Signature)\n"
        "Head, Department of CSE\n"
        "Name: Dr. Bhavna Sharma",
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_after=22.0,
    )
    _add_body(
        doc,
        "(Dean Signature)\n"
        "Dean, School of Engineering\n"
        "Name: Naveen Hemrajani",
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_after=0.0,
    )

    doc.add_page_break()

    # =========================================================================
    # 4. ACKNOWLEDGEMENT
    # =========================================================================
    _add_heading(doc, "ACKNOWLEDGEMENT", level=1)
    _add_body(
        doc,
        "I express my sincere gratitude to my project guide, Vibhav Dadhich, "
        "Teaching Assistant, Department of Computer Science and Engineering, JECRC "
        "University, Jaipur, for their continuous guidance, constructive feedback, and "
        "encouragement throughout the completion of this Major Project."
    )
    _add_body(
        doc,
        "I am grateful to Dr. Bhavna Sharma, Head, Department of CSE, and "
        "Naveen Hemrajani, Dean, School of Engineering, JECRC University, Jaipur, for providing "
        "academic resources and fostering a research-oriented environment. I also "
        "acknowledge the Knowledge Media Institute at The Open University for publicly "
        "releasing the Open University Learning Analytics Dataset (OULAD) via the UCI "
        "Machine Learning Repository."
    )
    _add_body(
        doc,
        "Finally, I thank my peers and family for their constant support and cooperation "
        "during this academic endeavor."
    )
    _add_body(doc, "\nAshish Kumar Sharma\nReg. No.: 23BCON1755", align=WD_ALIGN_PARAGRAPH.RIGHT, bold=True)

    doc.add_page_break()

    # =========================================================================
    # 5. ABSTRACT (16pt Bold Italic Heading + 2 Blank Lines + 12pt Italic + Keywords)
    # =========================================================================
    p_abs_h = doc.add_paragraph(style="Heading 2")
    p_abs_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs_h.paragraph_format.line_spacing = 1.5
    p_abs_h.paragraph_format.space_before = Pt(0)
    p_abs_h.paragraph_format.space_after = Pt(0)
    _set_run_font(p_abs_h.add_run("ABSTRACT"), size_pt=16.0, bold=True, italic=True)

    # Two blank lines (12 points) after the Abstract heading per JECRC format
    for _ in range(2):
        p_blank = doc.add_paragraph()
        p_blank.paragraph_format.line_spacing = 1.0
        p_blank.paragraph_format.space_before = Pt(0)
        p_blank.paragraph_format.space_after = Pt(0)
        _set_run_font(p_blank.add_run(""), size_pt=12.0)

    _add_body(doc, ABSTRACT_TEXT, italic=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=10.0)
    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.line_spacing = 1.5
    _set_run_font(p_kw.add_run("Keywords: "), size_pt=12.0, bold=True, italic=True)
    _set_run_font(
        p_kw.add_run(ABSTRACT_KEYWORDS.replace("Keywords: ", "")),
        size_pt=12.0,
        bold=False,
        italic=True,
    )

    doc.add_page_break()

    # =========================================================================
    # 6. TABLE OF CONTENTS (Order matching Sample Report)
    # =========================================================================
    _add_heading(doc, "TABLE OF CONTENTS", level=1)
    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_after = Pt(6)
    _set_run_font(
        p_note.add_run(
            "Note: Right-click and choose 'Update Field' (or press Ctrl+A then F9) in "
            "Microsoft Word after replacing placeholders to synchronize live page numbers."
        ),
        size_pt=10.0,
        italic=True,
    )

    toc_entries = [
        ("DECLARATION", "Preliminary Page (i)"),
        ("CERTIFICATE", "Preliminary Page (ii)"),
        ("ACKNOWLEDGEMENT", "Preliminary Page (iii)"),
        ("ABSTRACT", "Preliminary Page (iv)"),
        ("TABLE OF CONTENTS", "Preliminary Pages"),
        ("LIST OF TABLES", "Preliminary Pages"),
        ("LIST OF FIGURES", "Preliminary Pages"),
        ("LIST OF ABBREVIATIONS", "Preliminary Pages"),
        ("Chapter-1 Introduction", "1.1 Background of Study, 1.2 Problem Statement, 1.3 Objectives, 1.4 Scope"),
        ("Chapter-2 Literature Review / Analysis", "2.1 Related Work, 2.2 Comparative Study, 2.3 Feasibility Study (2.3.1–2.3.3)"),
        ("Chapter-3 System Design", "3.1 System Architecture, 3.2 UML (3.2.1–3.2.3), 3.3 DFD, 3.4 ER Diagram, 3.5 Database Design"),
        ("Chapter-4 Implementation", "4.1 Tools & Tech, 4.2 System Requirements (4.2.1–4.2.2), 4.3 Modules, 4.4 Algorithms & Logic"),
        ("Chapter-5 Testing & Results", "5.1 Test Plan, 5.2 Test Cases, 5.3 Output Screenshots, 5.4 Performance Analysis"),
        ("Chapter-6 Conclusion & Future Work", "6.1 Summary, 6.2 Achievements, 6.3 Limitations, 6.4 Future Scope"),
        ("Bibliography / References", "IEEE / Harvard Academic References"),
        ("Appendices", "Appendix A: User Manual, Appendix B: Screenshots, Appendix C: Code"),
    ]
    _add_table(doc, "Table of Contents Overview", ["Section", "Contents / Location"], toc_entries, font_size=10.0)

    doc.add_page_break()

    # =========================================================================
    # 7. LIST OF TABLES (Before List of Figures per Sample TOC)
    # =========================================================================
    _add_heading(doc, "LIST OF TABLES", level=1)
    list_of_tables = [
        ["Table 2.1", "Comparative Study of Literature vs. EduPredict AI", "Chapter 2"],
        ["Table 3.1", "SQLite Schema — prediction_history Table", "Chapter 3"],
        ["Table 3.2", "SQLite Schema — model_registry Table", "Chapter 3"],
        ["Table 3.3", "SQLite Schema — dataset_registry Table", "Chapter 3"],
        ["Table 4.1", "Tools and Technologies Stack", "Chapter 4"],
        ["Table 4.2", "Minimum and Recommended Hardware & Software Specifications", "Chapter 4"],
        ["Table 4.3", "Summary of Implemented Python Modules", "Chapter 4"],
        ["Table 5.1", "Automated Test Suite Execution Summary (46 / 46 Passed)", "Chapter 5"],
        ["Table 5.2", "Executed System Test Cases (TC-01 to TC-39)", "Chapter 5"],
        ["Table 5.3", "Model Evaluation Comparison on Held-Out 2014J Cohort (n = 11,260)", "Chapter 5"],
        ["Table 5.4", "Random Forest Per-Class Metrics (2014J, n = 11,260)", "Chapter 5"],
        ["Table 5.5", "Top 8 Global Features by TreeSHAP Mean |SHAP| (n = 200 Sample)", "Chapter 5"],
    ]
    _add_table(doc, "Index of Tables", ["Table No.", "Table Title", "Location"], list_of_tables, font_size=10.0)

    doc.add_page_break()

    # =========================================================================
    # 8. LIST OF FIGURES
    # =========================================================================
    _add_heading(doc, "LIST OF FIGURES", level=1)
    list_of_figures = [
        ["Figure 3.1", "Layered System Architecture of EduPredict AI", "Chapter 3"],
        ["Figure 3.2", "UML Use Case Diagram of EduPredict AI", "Chapter 3"],
        ["Figure 3.3", "UML Activity Diagram for Prediction and Risk Stratification", "Chapter 3"],
        ["Figure 3.4", "UML Sequence Diagram for Explainable Student Prediction", "Chapter 3"],
        ["Figure 3.5", "Level 0 Data Flow Diagram (Context Diagram) of EduPredict AI", "Chapter 3"],
        ["Figure 3.6", "Level 1 Data Flow Diagram of EduPredict AI", "Chapter 3"],
        ["Figure 3.7", "Entity-Relationship Diagram (OULAD Source & Application Entities)", "Chapter 3"],
        ["Figure 3.8", "Physical SQLite Database Schema Diagram (database/schema.sql)", "Chapter 3"],
        ["Figure 5.1", "OULAD Final Academic Results Distribution (n = 32,593)", "Chapter 5"],
        ["Figure 5.2", "VLE Activity Clicks and Engagement by Final Outcome", "Chapter 5"],
        ["Figure 5.3", "Held-Out 2014J Confusion Matrices Across All Three Models (n = 11,260)", "Chapter 5"],
        ["Figure 5.4", "Held-Out 2014J Cohort Risk Category Distribution (Random Forest)", "Chapter 5"],
        ["Figure 5.5", "Global Feature Importance via TreeSHAP (Mean |SHAP|, n = 200)", "Chapter 5"],
        ["Figure 5.6", "Global Importance and Local SHAP Waterfall Panel", "Chapter 5"],
        ["Figure B.1 – B.12", "Live Application UI & Empirical EDA/SHAP Visualizations", "Appendix B"],
    ]
    _add_table(doc, "Index of Figures", ["Figure No.", "Figure Title", "Location"], list_of_figures, font_size=10.0)

    doc.add_page_break()

    # =========================================================================
    # 9. LIST OF ABBREVIATIONS
    # =========================================================================
    _add_heading(doc, "LIST OF ABBREVIATIONS", level=1)
    abbrevs = [
        ["AI / ML", "Artificial Intelligence / Machine Learning"],
        ["XAI", "Explainable Artificial Intelligence"],
        ["SHAP", "SHapley Additive exPlanations"],
        ["OULAD", "Open University Learning Analytics Dataset"],
        ["VLE", "Virtual Learning Environment"],
        ["TMA / CMA", "Tutor-Marked Assessment / Computer-Marked Assessment"],
        ["EDA", "Exploratory Data Analysis"],
        ["CV", "Cross-Validation"],
        ["LR / RF / GB", "Logistic Regression / Random Forest / Gradient Boosting"],
        ["DFD / ERD / UML", "Data Flow Diagram / Entity-Relationship Diagram / Unified Modeling Language"],
        ["SQL / DDL", "Structured Query Language / Data Definition Language"],
        ["CSV / PDF / JSON", "Comma-Separated Values / Portable Document Format / JavaScript Object Notation"],
        ["PII", "Personally Identifiable Information"],
        ["IMD", "Index of Multiple Deprivation"],
        ["KPI", "Key Performance Indicator"],
    ]
    _add_table(doc, "Abbreviations Used in Report", ["Abbreviation", "Full Form"], abbrevs, font_size=10.0)

    # =========================================================================
    # SECTION 1: MAIN BODY (ARABIC PAGE NUMBERING STARTING AT 1)
    # =========================================================================
    sec1 = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section_layout(sec1)
    sec1.different_first_page_header_footer = False
    _set_page_numbering(sec1, fmt="decimal", start=1)

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    _add_heading(doc, "CHAPTER 1: INTRODUCTION", level=0)

    _add_heading(doc, "1.1 Background of Study", level=1)
    _add_body(
        doc,
        "Higher-education institutions have widely adopted Virtual Learning Environments (VLEs) "
        "and digital assessment platforms to deliver course materials, conduct formative "
        "evaluations, and facilitate asynchronous peer interaction. These platforms continuously "
        "generate granular behavioral logs, enrollment metadata, and assessment submission "
        "histories. When analyzed systematically using Educational Data Mining (EDM) and Learning "
        "Analytics techniques, this educational telemetry provides actionable early signals of "
        "student engagement, academic mastery, and disengagement."
    )
    _add_body(
        doc,
        "In the Open University Learning Analytics Dataset (OULAD), spanning 32,593 module-presentation "
        "enrollments across 28,785 unique students, empirical exploration reveals that 31.16% "
        "(10,156) of enrollments end in withdrawal and 21.64% (7,052) end in failure, totaling "
        "52.80% non-completion or non-pass outcomes. Traditional end-of-semester grading detects "
        "struggling learners only after final examinations, when academic intervention is no longer "
        "effective. Early-warning machine learning systems address this gap by predicting outcome "
        "probabilities during the active term and prioritizing advisor outreach."
    )

    _add_heading(doc, "1.2 Problem Statement", level=1)
    _add_body(
        doc,
        "Existing student performance prediction prototypes frequently suffer from three critical "
        "methodological and engineering flaws that undermine academic validity and real-world adoption: "
        "(1) target leakage, where future outcomes such as course unregistration dates or end-of-term "
        "examination scores are inadvertently mixed into early-warning models, artificially inflating "
        "accuracy; (2) opaque black-box predictions that offer no insight into why a student is "
        "flagged as at-risk, reducing educator trust; and (3) lack of production safeguards, including "
        "absent input validation, unmitigated class imbalance, and exposure of student identifiers."
    )
    _add_body(
        doc,
        "There is a clear need for a modular, leakage-free, explainable machine learning system "
        "that predicts multi-class academic outcomes (Distinction, Pass, Fail, Withdrawn) strictly "
        "from pre-cutoff early-term data, communicates calibrated uncertainty and heuristic risk "
        "tiers transparently, and provides interactive visual and PDF reporting for faculty advisors."
    )

    _add_heading(doc, "1.3 Objectives of the Project", level=1)
    _add_bullet(doc, "Leakage-Free Data Pipeline: ", "Ingest, validate, and analyze OULAD relational tables while enforcing a Day-90 prediction cutoff, excluding identifiers and withdrawal dates, and fitting preprocessing strictly on chronological training splits.")
    _add_bullet(doc, "Comparative Machine Learning Modeling: ", "Train and evaluate Logistic Regression, Random Forest, and Gradient Boosting with explicit class imbalance handling under identical Stratified K-Fold CV and unseen chronological test evaluation.")
    _add_bullet(doc, "Risk Stratification & Uncertainty Quantification: ", "Classify predictions into Low, Medium, and High Risk tiers derived from P(Fail) + P(Withdrawn), accompanied by confidence margins and Shannon entropy.")
    _add_bullet(doc, "SHAP Explainability Integration: ", "Compute global feature importance and local waterfall explanations via TreeSHAP with graceful fallbacks and explicit non-causal disclaimers.")
    _add_bullet(doc, "End-to-End Application & Persistence: ", "Deliver an interactive Streamlit SaaS dashboard backed by SQLite registries, CSV/PDF report exports, security validation, and automated pytest verification.")

    _add_heading(doc, "1.4 Scope of the Project", level=1)
    _add_body(
        doc,
        "EduPredict AI focuses on higher-education tabular cohort analytics using the seven "
        "official OULAD CSV tables (courses, assessments, vle, studentInfo, studentRegistration, "
        "studentAssessment, and studentVle). The predictive horizon is anchored at Day 90 of each "
        "234–269 day module presentation, generating 36 leakage-free input features (73 after one-hot "
        "encoding). The application covers dataset exploration, empirical EDA, single and batch CSV "
        "predictions, cohort risk segmentation, model comparison, SHAP visual explanations, SQLite "
        "history logging, and academic PDF export. Predictions serve as decision-support estimates "
        "for educators rather than autonomous grading or guaranteed outcome determinations."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 2: LITERATURE REVIEW
    # =========================================================================
    _add_heading(doc, "CHAPTER 2: LITERATURE REVIEW / ANALYSIS", level=0)

    _add_heading(doc, "2.1 Related Work", level=1)
    _add_body(
        doc,
        "Kuzilek et al. (2017) introduced the Open University Learning Analytics Dataset (OULAD) in "
        "Scientific Data, establishing a standardized benchmark containing anonymized demographic "
        "attributes, assessment submissions, and daily Virtual Learning Environment (VLE) clickstream "
        "summaries across 22 module-presentations. Their release specifically highlighted the "
        "importance of temporal VLE interactions and relational integrity in distance-learning analytics."
    )
    _add_body(
        doc,
        "Waheed et al. (2020) applied deep artificial neural networks to handcrafted VLE clickstream "
        "features from OULAD, demonstrating that engagement-derived attributes significantly outperform "
        "purely demographic baselines when identifying at-risk learners. Similarly, Irawan and Sudarmaji "
        "compared Gradient Boosting (XGBoost), Random Forest, CNN, and LSTM architectures on OULAD, "
        "confirming that tree-based gradient boosting ensembles remain highly competitive on structured "
        "tabular educational records."
    )
    _add_body(
        doc,
        "Omarbekova et al. evaluated Logistic Regression, Support Vector Machines, Random Forest, and "
        "XGBoost for early academic performance prediction on OULAD, emphasizing the necessity of "
        "addressing class imbalance across Distinction, Pass, Fail, and Withdrawn outcomes. Kamel "
        "likewise investigated ensemble classifiers including Random Forest and Gradient Boosting "
        "Decision Trees using 5-fold cross-validation over VLE behavioral features."
    )
    _add_body(
        doc,
        "To resolve the opacity of ensemble models, Lundberg and Lee (2017) unified local feature "
        "attribution methods under SHapley Additive exPlanations (SHAP), proving that Shapley values "
        "uniquely satisfy local accuracy, missingness, and consistency. Lundberg et al. (2020) further "
        "introduced TreeSHAP, enabling exact polynomial-time local explanations and global structure "
        "understanding for tree ensembles such as Random Forest (Breiman, 2001) and Gradient Boosting "
        "(Friedman, 2001). EduPredict AI synthesizes these advances into a unified, leakage-safe "
        "early-warning workflow built with Scikit-learn (Pedregosa et al., 2011)."
    )

    _add_heading(doc, "2.2 Comparative Study", level=1)
    comp_lit_rows = [
        ["Kuzilek et al. (2017)", "OULAD Benchmark", "Dataset & relational schema", "No end-to-end prediction app or SHAP UI"],
        ["Waheed et al. (2020)", "Deep ANN on VLE", "High accuracy on VLE logs", "Limited local explainability; heavy deep model"],
        ["Irawan & Sudarmaji", "RF, XGBoost, CNN, LSTM", "Tabular boosting superiority", "Binary dropout focus; no advisor PDF reporting"],
        ["Omarbekova et al.", "LR, SVM, RF, XGBoost", "Imbalance handling on OULAD", "Research script; lacks SQLite & interactive UI"],
        ["EduPredict AI (Proposed)", "LR, RF, GB + TreeSHAP", "Day-90 cutoff, temporal split, TreeSHAP, SQLite, PDF/CSV UI", "Scoped to historical 2013–2014 OULAD cohorts"],
    ]
    _add_table(
        doc,
        "Table 2.1: Comparative Study of Existing Literature vs. EduPredict AI",
        ["Study / System", "Models / Focus", "Key Strength", "Gap / Scope Comparison"],
        comp_lit_rows,
        font_size=9.5,
    )

    _add_heading(doc, "2.3 Feasibility Study", level=1)

    _add_heading(doc, "2.3.1 Technical Feasibility", level=2)
    _add_body(
        doc,
        "EduPredict AI relies exclusively on mature, open-source Python libraries (Pandas, NumPy, "
        "Scikit-learn, SHAP, Plotly, Matplotlib, fpdf2, SQLite, and Streamlit). All seven OULAD CSV "
        "files—including the 453 MB, 10.65-million-row studentVle table—load and aggregate within "
        "seconds on standard workstation hardware, and trained Joblib pipelines score 11,260 cohort "
        "records in ~2.06 seconds."
    )

    _add_heading(doc, "2.3.2 Economic Feasibility", level=2)
    _add_body(
        doc,
        "The entire software stack is free and open-source with zero licensing fees or paid cloud API "
        "dependencies. Local SQLite persistence and Joblib serialization eliminate external database "
        "hosting costs, making deployment highly economical for university departments."
    )

    _add_heading(doc, "2.3.3 Operational Feasibility", level=2)
    _add_body(
        doc,
        "The Streamlit SaaS interface provides intuitive dark-navy sidebar navigation, preset sample "
        "loading, clear estimate disclaimers, visual risk badges, and one-click PDF/CSV exports so "
        "faculty advisors without programming experience can interpret risk factors and export "
        "review reports effortlessly."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 3: SYSTEM DESIGN
    # =========================================================================
    _add_heading(doc, "CHAPTER 3: SYSTEM DESIGN", level=0)

    _add_heading(doc, "3.1 System Architecture", level=1)
    _add_body(
        doc,
        "EduPredict AI follows a four-tier modular architecture separating raw data persistence, "
        "offline feature engineering and training pipelines, online inference and SHAP explainability, "
        "and the interactive Streamlit presentation layer. Training pipelines and inference wrappers "
        "are strictly decoupled while sharing the exact fitted scikit-learn ColumnTransformer."
    )
    _add_figure(
        doc,
        DIAGRAMS_DIR / "01_system_architecture.png",
        "Figure 3.1: Layered System Architecture of EduPredict AI",
        width_inches=5.8,
    )

    _add_heading(doc, "3.2 UML Diagrams", level=1)

    _add_heading(doc, "3.2.1 Use Case Diagram", level=2)
    _add_body(
        doc,
        "Figure 3.2 illustrates interactions between three primary actors—Academic Advisor/Faculty, "
        "Reviewer/Coordinator, and ML Engineer/Admin—and the seven core use cases supported by "
        "EduPredict AI."
    )
    _add_figure(
        doc,
        DIAGRAMS_DIR / "02_use_case_diagram.png",
        "Figure 3.2: UML Use Case Diagram of EduPredict AI",
        width_inches=5.5,
    )

    _add_heading(doc, "3.2.2 Activity Diagram", level=2)
    _add_body(
        doc,
        "Figure 3.3 depicts the step-by-step control flow for student prediction requests, including "
        "strict schema/bounds/leakage validation, decision branching on invalid inputs, risk "
        "classification, TreeSHAP explanation generation, PII-free SQLite logging, and export."
    )
    _add_figure(
        doc,
        DIAGRAMS_DIR / "03_activity_diagram.png",
        "Figure 3.3: UML Activity Diagram for Prediction and Risk Stratification",
        width_inches=5.1,
    )

    _add_heading(doc, "3.2.3 Sequence Diagram", level=2)
    _add_body(
        doc,
        "Figure 3.4 details the runtime message sequence across the Streamlit UI, EduPredictEngine, "
        "EduPredictExplainer (TreeSHAP), and SQLite persistence layer during an explainable prediction."
    )
    _add_figure(
        doc,
        DIAGRAMS_DIR / "04_sequence_diagram.png",
        "Figure 3.4: UML Sequence Diagram for Explainable Student Prediction",
        width_inches=5.8,
    )

    _add_heading(doc, "3.3 Data Flow Diagram", level=1)
    _add_body(
        doc,
        "Figure 3.5 presents the Level 0 Context Diagram, framing EduPredict AI as a single "
        "system boundary interacting with four external entities: the OULAD Raw Repository, "
        "Academic Advisor/Faculty, ML Engineer/System Admin, and Reviewer/Coordinator. "
        "Figure 3.6 decomposes this boundary into the Level 1 Data Flow Diagram across six core "
        "processes (1.0–6.0) and four persistent data stores (D1–D4)."
    )
    _add_figure(
        doc,
        DIAGRAMS_DIR / "05_dfd_level_0.png",
        "Figure 3.5: Level 0 Data Flow Diagram (Context Diagram) of EduPredict AI",
        width_inches=5.8,
    )
    _add_figure(
        doc,
        DIAGRAMS_DIR / "06_dfd_level_1.png",
        "Figure 3.6: Level 1 Data Flow Diagram of EduPredict AI",
        width_inches=5.8,
    )

    _add_heading(doc, "3.4 ER Diagram", level=1)
    _add_body(
        doc,
        "Figure 3.7 maps both the seven relational OULAD source tables (joined via composite keys "
        "code_module, code_presentation, id_student, id_assessment, and id_site) and the three "
        "application SQLite tables (prediction_history, model_registry, and dataset_registry)."
    )
    _add_figure(
        doc,
        DIAGRAMS_DIR / "07_er_diagram.png",
        "Figure 3.7: Entity-Relationship Diagram (OULAD Source & Application Entities)",
        width_inches=5.8,
    )

    _add_heading(doc, "3.5 Database Design", level=1)
    _add_body(
        doc,
        "The application uses SQLite (database/edupredict.db) initialized automatically from "
        "database/schema.sql. All queries are parameterized via '?' placeholders, and "
        "SENSITIVE_OR_IDENTIFIER_FIELDS strips identifiers and demographic PII before persistence. "
        "Figure 3.8 depicts the physical SQLite database schema, unique constraints, and indexes."
    )
    _add_figure(
        doc,
        DIAGRAMS_DIR / "08_database_schema.png",
        "Figure 3.8: Physical SQLite Database Schema Diagram (database/schema.sql)",
        width_inches=5.2,
    )

    _add_table(
        doc,
        "Table 3.1: SQLite Schema — prediction_history Table",
        ["Column Name", "Data Type", "Constraints", "Description"],
        [
            ["id", "INTEGER", "PRIMARY KEY AUTOINCREMENT", "Unique prediction log identifier"],
            ["prediction_timestamp", "TEXT", "NOT NULL", "UTC ISO-8601 timestamp"],
            ["input_features", "TEXT", "NOT NULL", "JSON snapshot (PII & IDs stripped)"],
            ["predicted_outcome", "TEXT", "NOT NULL", "Distinction, Pass, Fail, or Withdrawn"],
            ["risk_category", "TEXT", "NOT NULL", "Low Risk, Medium Risk, or High Risk"],
            ["class_probabilities", "TEXT", "NOT NULL", "JSON mapping of 4 class probabilities"],
            ["model_version", "TEXT", "NOT NULL", "Model name and cutoff tag"],
            ["source_mode / code_module", "TEXT", "DEFAULT 'single' / NULL", "Origin mode and course code"],
            ["unfavorable_probability / confidence_score", "REAL", "NOT NULL", "P(Fail)+P(Withdrawn) and top probability"],
        ],
        font_size=9.5,
    )

    _add_table(
        doc,
        "Table 3.2: SQLite Schema — model_registry Table",
        ["Column Name", "Data Type", "Constraints", "Description"],
        [
            ["id", "INTEGER", "PRIMARY KEY AUTOINCREMENT", "Registry primary key"],
            ["model_name", "TEXT", "NOT NULL", "Logistic Regression, Random Forest, or Gradient Boosting"],
            ["model_version", "TEXT", "NOT NULL, UQ(name, ver)", "Version tag (cutoff-d90-seed42)"],
            ["training_date", "TEXT", "NOT NULL", "UTC timestamp of training run"],
            ["evaluation_metrics", "TEXT", "NOT NULL", "JSON test & CV metrics"],
            ["selected_status", "TEXT", "NOT NULL DEFAULT 'candidate'", "'selected' for best model else 'candidate'"],
        ],
        font_size=9.5,
    )

    _add_table(
        doc,
        "Table 3.3: SQLite Schema — dataset_registry Table",
        ["Column Name", "Data Type", "Constraints", "Description"],
        [
            ["id", "INTEGER", "PRIMARY KEY AUTOINCREMENT", "Registry primary key"],
            ["dataset_name", "TEXT", "NOT NULL", "Cohort partition name (Train 2013B-2014B / Test 2014J)"],
            ["dataset_version", "TEXT", "NOT NULL, UQ(name, ver)", "Cutoff tag + SHA-256 prefix"],
            ["upload_date", "TEXT", "NOT NULL", "UTC registration timestamp"],
            ["record_count", "INTEGER", "NOT NULL", "Exact number of records (21,333 / 11,260)"],
        ],
        font_size=9.5,
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 4: IMPLEMENTATION
    # =========================================================================
    _add_heading(doc, "CHAPTER 4: IMPLEMENTATION", level=0)

    _add_heading(doc, "4.1 Tools & Technologies Used", level=1)
    tech_rows = [
        ["Python", "3.15.2", "Core programming language"],
        ["Streamlit", "1.68.0", "Interactive SaaS dashboard and multipage web UI"],
        ["Pandas / NumPy", "3.1.2 / 2.5.5", "Tabular data wrangling, aggregation, and numerical computing"],
        ["Scikit-learn", "1.9.1", "Preprocessing pipelines, StratifiedKFold CV, and ML classifiers"],
        ["SHAP", "0.54.1", "TreeSHAP, LinearExplainer, and KernelExplainer attributions"],
        ["Plotly / Matplotlib", "7.2.0 / 3.11.2", "Interactive UI charts and static publication figures"],
        ["SQLite (sqlite3)", "Built-in", "Local relational persistence for history and registries"],
        ["Joblib", "1.6.0", "Model and preprocessing pipeline serialization"],
        ["fpdf2", "2.9.0", "Downloadable multi-section academic PDF report generation"],
        ["Pytest", "9.2.0", "Automated unit, integration, validation, and security testing"],
    ]
    _add_table(doc, "Table 4.1: Tools and Technologies Stack", ["Technology", "Verified Version", "Role in EduPredict AI"], tech_rows, font_size=9.5)

    _add_heading(doc, "4.2 System Requirements", level=1)

    _add_heading(doc, "4.2.1 Hardware Requirements", level=2)
    _add_table(
        doc,
        "Table 4.2: Minimum and Recommended Hardware & Software Specifications",
        ["Category", "Minimum Requirement", "Recommended Environment"],
        [
            ["Processor", "Dual-core 64-bit CPU (2.0 GHz)", "Quad-core Intel i5 / Ryzen 5 or higher"],
            ["RAM", "4 GB (for inference UI)", "8–16 GB (for full 10.65M-row VLE ingestion)"],
            ["Storage", "2 GB free disk space", "5 GB SSD (raw OULAD + models + processed splits)"],
            ["Operating System", "Windows 10 / Linux / macOS", "Windows 11 64-bit with Python 3.11–3.15"],
        ],
        font_size=9.5,
    )

    _add_heading(doc, "4.2.2 Software Requirements", level=2)
    _add_body(
        doc,
        "Python 3.11 or higher (verified on Python 3.15.2) with virtual environment isolation (.venv), "
        "dependencies listed in requirements.txt, and a modern web browser (Chrome or Edge) to view "
        "the Streamlit application served on localhost."
    )

    _add_heading(doc, "4.3 Modules Description", level=1)
    mod_rows = [
        ["src/data_loader.py", "Discovers OULAD CSVs, parses '?' as NaN, validates schemas, profiles duplicates/missingness, and verifies 8 foreign-key joins."],
        ["src/eda.py", "Executes all 10 empirical OULAD EDA analyses and exports 10 labeled Matplotlib PNG charts to documentation/screenshots/."],
        ["src/feature_engineering.py", "Enforces Day-90 temporal cutoff, excludes IDs and date_unregistration, and builds 36 documented model features."],
        ["src/preprocessing.py", "Performs chronological train (2013B–2014B) / test (2014J) split and fits train-only ColumnTransformer (73 output features)."],
        ["src/train.py & evaluate.py", "Trains LR, RF, and GB with class imbalance handling, 5-fold Stratified CV, holdout evaluation, and artifact persistence."],
        ["src/predict.py", "Validates single/batch inputs, neutralizes CSV formula injection, detects corrupt artifacts, computes uncertainty, and assigns risk tiers."],
        ["src/explainability.py", "Computes exact TreeSHAP global/local attributions, maps one-hot SHAP sums back to 36 raw features, and generates waterfall plots."],
        ["database/db.py & schema.sql", "Manages SQLite auto-init, PII sanitization, parameterized filtering/deletes, and model/dataset registry synchronization."],
        ["pages/*.py & components/*.py", "Implements the 8-page dark-navy SaaS Streamlit UI, reusable KPI cards, Plotly charts, upload limits, and PDF/CSV exporters."],
    ]
    _add_table(doc, "Table 4.3: Summary of Implemented Python Modules", ["Module Path", "Core Responsibility"], mod_rows, font_size=9.5)

    _add_heading(doc, "4.4 Algorithms / Logic Used", level=1)
    _add_body(
        doc,
        "1. Temporal Feature Cutoff & Preprocessing: All dynamic events from studentVle and "
        "studentAssessment are filtered to date <= 90 and date_submitted <= 90. Missing numeric "
        "features (such as mean_score_by_cutoff when 0 assessments are submitted) are imputed with "
        "training medians and standardized via StandardScaler; categorical attributes are imputed with "
        "'Missing' and one-hot encoded via OneHotEncoder(handle_unknown='ignore')."
    )
    _add_body(
        doc,
        "2. Multiclass Classifiers & Imbalance Mitigation: Three scikit-learn models are trained with "
        "random_state=42: Logistic Regression (max_iter=1000, class_weight='balanced'), Random Forest "
        "(n_estimators=250, max_depth=16, min_samples_leaf=5, class_weight='balanced_subsample'), and "
        "Gradient Boosting (n_estimators=120, learning_rate=0.06, max_depth=4, subsample=0.8) using "
        "compute_sample_weight('balanced', y_train). Best-model selection prioritizes Macro F1 and "
        "Balanced Accuracy rather than raw Accuracy."
    )
    _add_body(
        doc,
        "3. Risk Classification Heuristic & TreeSHAP: For each student, P(Unfavorable) = P(Fail) + "
        "P(Withdrawn) maps to Low Risk (< 0.35), Medium Risk ([0.35, 0.60)), or High Risk (>= 0.60). "
        "These heuristic advisor-triage thresholds are explicitly documented as non-validated operational "
        "cutoffs. Local explanations are computed via TreeSHAP, verifying base_value + sum(SHAP) == "
        "predicted_probability (additivity error < 1e-4)."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 5: TESTING AND RESULTS
    # =========================================================================
    _add_heading(doc, "CHAPTER 5: TESTING & RESULTS", level=0)

    _add_heading(doc, "5.1 Test Plan", level=1)
    _add_body(
        doc,
        "Testing was conducted using pytest across five testing methodologies: Unit Testing, "
        "Integration Testing, Input Validation Testing, Functional Testing, and Error Handling "
        "Testing. Synthetic fixtures and the chronological 2014J holdout cohort were strictly "
        "isolated from training splits (2013B–2014B). Following security, Mermaid diagram, "
        "and presentation verification additions, the complete suite expanded to 46 automated "
        "tests across 16 test files, alongside a formal 39-case JUnit XML-verified Test Case "
        "Matrix (TC-01 through TC-39)."
    )
    _add_table(
        doc,
        "Table 5.1: Automated Test Suite Execution Summary",
        ["Execution Metric", "Verified Value"],
        [
            ["Test Framework", "pytest 9.2.0 (Python 3.15.2)"],
            ["JUnit-Cataloged Test Cases", "39 / 39 Passed (0 Failed, 0 Skipped)"],
            ["Complete Automated Suite", "46 / 46 Passed (0 Failed, 0 Skipped)"],
            ["Dependency Health Check (pip check)", "0 broken or conflicting dependencies"],
        ],
        font_size=10.0,
    )

    _add_heading(doc, "5.2 Test Cases", level=1)
    _add_body(
        doc,
        "Table 5.2 presents the formal test case verification matrix generated directly from "
        "pytest JUnit XML output (reports/test_cases.csv)."
    )
    tc_rows = [
        [
            r["Test Case ID"],
            r["Category"],
            r["Testing Type"],
            r["Test Scenario"],
            r["Expected Output"],
            r["Actual Output"],
            r["Status"],
        ]
        for _, r in tc_df.iterrows()
    ]
    _add_table(
        doc,
        "Table 5.2: Executed System Test Cases (TC-01 to TC-39)",
        ["TC ID", "Category", "Type", "Scenario", "Expected", "Actual", "Status"],
        tc_rows,
        font_size=7.5,
    )

    _add_heading(doc, "5.3 Output Screenshots", level=1)
    _add_body(
        doc,
        "Figures 5.1 through 5.6 present actual empirical outputs generated directly from the "
        "OULAD dataset, trained Random Forest / Gradient Boosting / Logistic Regression pipelines, "
        "and TreeSHAP explainability module."
    )
    _add_figure(doc, SCREENSHOTS_DIR / "eda_02_final_results.png", "Figure 5.1: OULAD Final Academic Results Distribution (n = 32,593)", width_inches=5.4)
    _add_figure(doc, SCREENSHOTS_DIR / "eda_07_vle_engagement.png", "Figure 5.2: VLE Activity Clicks and Engagement by Final Outcome", width_inches=5.4)
    _add_figure(doc, REPORTS_DIR / "confusion_matrices.png", "Figure 5.3: Held-Out 2014J Confusion Matrices Across All Three Models (n = 11,260)", width_inches=5.7)
    _add_figure(doc, SCREENSHOTS_DIR / "risk_2014j_distribution.png", "Figure 5.4: Held-Out 2014J Cohort Risk Category Distribution (Random Forest)", width_inches=5.0)
    _add_figure(doc, SCREENSHOTS_DIR / "shap_global_bar.png", "Figure 5.5: Global Feature Importance via TreeSHAP (Mean |SHAP|, n = 200)", width_inches=5.2)
    _add_figure(doc, SCREENSHOTS_DIR / "shap_global_and_local_panel.png", "Figure 5.6: Global Importance and Local SHAP Waterfall Panel", width_inches=5.7)

    _add_heading(doc, "5.4 Performance Analysis", level=1)
    _add_body(
        doc,
        "Table 5.3 summarizes actual performance on the chronological 2014J test cohort (n = 11,260) "
        "alongside 5-fold Stratified Cross-Validation on 2013B–2014B (n = 21,333). Random Forest "
        "achieved the highest Macro F1 (0.5717), Weighted F1 (0.6160), and Accuracy (0.6005) with "
        "low CV variance (±0.0047), and was therefore selected as best_model.joblib. Gradient Boosting "
        "attained slightly higher Balanced Accuracy (0.5943 vs. 0.5857) due to aggressive sample "
        "weighting on minority classes, while Logistic Regression served as a strong linear baseline "
        "(Macro F1 = 0.5427). Because all predictions occur strictly at Day 90 without leakage, "
        "distinguishing borderline Fail (F1 = 0.4027) from Pass or later Withdrawals before final "
        "exams yields realistic ~0.57–0.60 early-warning performance."
    )

    comp_rows = [
        [
            r["model_name"],
            f"{r['accuracy']:.4f}",
            f"{r['balanced_accuracy']:.4f}",
            f"{r['macro_f1']:.4f}",
            f"{r['weighted_f1']:.4f}",
            f"{r['cv_macro_f1_mean']:.4f} ± {r['cv_macro_f1_std']:.4f}",
        ]
        for _, r in comp_df.iterrows()
    ]
    _add_table(
        doc,
        "Table 5.3: Model Evaluation Comparison on Held-Out 2014J Cohort (n = 11,260)",
        ["Model", "Test Acc.", "Balanced Acc.", "Macro F1", "Weighted F1", "5-Fold CV Macro F1"],
        comp_rows,
        font_size=9.5,
    )

    rf_eval = next(m for m in eval_json["test_evaluations"] if m["model_name"] == "Random Forest")
    rf_rows = [
        [
            cls_name,
            f"{stats['precision']:.4f}",
            f"{stats['recall']:.4f}",
            f"{stats['f1_score']:.4f}",
            f"{stats['support']:,}",
        ]
        for cls_name, stats in rf_eval["per_class_report"].items()
    ]
    _add_table(
        doc,
        "Table 5.4: Random Forest Per-Class Metrics (2014J, n = 11,260) and Top SHAP Features",
        ["Outcome Class", "Precision", "Recall", "F1-Score", "Support"],
        rf_rows,
        font_size=9.5,
    )

    top_shap_rows = [
        [
            r["feature"],
            f"{r['mean_abs_shap']:.5f}",
            f"{r['mean_abs_shap_Distinction']:.5f}",
            f"{r['mean_abs_shap_Pass']:.5f}",
            f"{r['mean_abs_shap_Fail']:.5f}",
            f"{r['mean_abs_shap_Withdrawn']:.5f}",
        ]
        for _, r in shap_df.head(8).iterrows()
    ]
    _add_table(
        doc,
        "Table 5.5: Top 8 Global Features by TreeSHAP Mean |SHAP| (n = 200 Sample)",
        ["Feature", "Mean |SHAP|", "Distinction", "Pass", "Fail", "Withdrawn"],
        top_shap_rows,
        font_size=9.0,
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 6: CONCLUSION AND FUTURE WORK
    # =========================================================================
    _add_heading(doc, "CHAPTER 6: CONCLUSION & FUTURE WORK", level=0)

    _add_heading(doc, "6.1 Summary of Project", level=1)
    _add_body(
        doc,
        "EduPredict AI successfully delivers an end-to-end, explainable academic performance "
        "prediction and risk analysis system built on real higher-education telemetry from OULAD. "
        "Across six core engineering milestones—data ingestion and validation, empirical EDA, "
        "Day-90 leakage-free preprocessing, imbalance-aware model benchmarking, TreeSHAP "
        "explainability, and an 8-page Streamlit SaaS interface with SQLite persistence and PDF "
        "reporting—the system demonstrates how transparent ML workflows can assist early academic advising."
    )

    _add_heading(doc, "6.2 Achievements", level=1)
    _add_bullet(doc, "Strict Leakage Prevention: ", "Guaranteed zero future-event or identifier leakage via Day-90 temporal filtering, chronological cohort splitting (2013B–2014B vs. 2014J), and train-only scaling.")
    _add_bullet(doc, "Verified Multi-Model Benchmarking: ", "Trained and compared Logistic Regression, Random Forest, and Gradient Boosting with balanced weighting, selecting Random Forest (Macro F1 = 0.5717).")
    _add_bullet(doc, "Exact Multiclass Explainability: ", "Integrated TreeSHAP with verified probability additivity (0.0 error) and human-readable 36-feature attribution grouping.")
    _add_bullet(doc, "Security & Reliability Hardening: ", "Enforced CSV upload limits, formula-injection sanitization, PII-stripped SQLite persistence, corrupted artifact detection, and 46 passing pytest checks.")

    _add_heading(doc, "6.3 Limitations", level=1)
    _add_bullet(doc, "Day-90 Predictive Horizon: ", "Excluding post-Day-90 exams and withdrawals limits four-class Macro F1 to 0.5717, particularly on borderline Fail vs. Pass cases.")
    _add_bullet(doc, "Heuristic Risk Thresholds: ", "The 0.35 and 0.60 cutoffs on P(Fail)+P(Withdrawn) are operational triage heuristics and are not clinically or scientifically validated across institutions.")
    _add_bullet(doc, "Historical Institutional Scope: ", "Models are trained solely on 2013–2014 UK Open University courses and require local recalibration before deployment at other universities.")
    _add_bullet(doc, "Associational Explanations: ", "SHAP attributions describe statistical feature associations inside the model and must not be interpreted as causal mechanisms of academic failure.")

    _add_heading(doc, "6.4 Future Scope", level=1)
    _add_bullet(doc, "Multi-Checkpoint Rolling Models: ", "Train weekly or milestone-specific models (Days 30, 60, 90, 120) to track risk trajectories dynamically over the semester.")
    _add_bullet(doc, "Probability Calibration & Cost-Sensitive Tuning: ", "Apply isotonic/Platt calibration and advisor-capacity threshold optimization to tune precision-recall trade-offs.")
    _add_bullet(doc, "Live LMS Integration: ", "Connect directly to Moodle or Canvas APIs with role-based authentication for real-time institutional early-warning workflows.")

    doc.add_page_break()

    # =========================================================================
    # FINAL SECTION: BIBLIOGRAPHY, APPENDICES A, B, C
    # =========================================================================
    _add_heading(doc, "BIBLIOGRAPHY / REFERENCES", level=0)
    references = [
        "[1] Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. Scientific Data, 4, Article 170171. https://doi.org/10.1038/sdata.2017.171",
        "[2] UCI Machine Learning Repository. Open University Learning Analytics Dataset (Dataset ID 349). https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset",
        "[3] Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems (NeurIPS 30), pp. 4765–4774.",
        "[4] Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2(1), 56–67.",
        "[5] Waheed, H., Hassan, S.-U., Aljohani, N. R., Hardman, J., Alelyani, S., & Nawaz, R. (2020). Predicting academic performance of students from VLE big data using deep learning models. Computers in Human Behavior, 104, 106189. https://doi.org/10.1016/j.chb.2019.106189",
        "[6] Irawan, D., & Sudarmaji. Comparative Analysis of Deep Learning and Gradient Boosting for Student Dropout Prediction on OULAD. JUITA: Jurnal Informatika. https://doi.org/10.30595/juita.v14i3.31098",
        "[7] Omarbekova, A., Nazyrova, A., Bekmanova, G., et al. Comparative Evaluation of Machine Learning Models for Early Prediction of Student Academic Performance Using the Open University Learning Analytics Dataset. International Journal of Interactive Mobile Technologies (iJIM). https://doi.org/10.3991/ijim.v20i17.62574",
        "[8] Kamel, A. A. E.-B. A. A. Early Identification of At-Risk Students in Virtual Learning Environments Using Ensemble Machine Learning and Behavioural Analytics. International Journal of Artificial Intelligence and Emerging Technology (IJAIET). https://doi.org/10.54216/IJAIET.050103",
        "[9] Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research (JMLR), 12, 2825–2830.",
        "[10] Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324",
        "[11] Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. The Annals of Statistics, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451",
    ]
    for ref in references:
        _add_body(doc, ref, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=5.0)

    doc.add_page_break()

    # Appendix A: User Manual
    _add_heading(doc, "APPENDIX A: USER MANUAL", level=0)
    _add_body(doc, r"1. Environment Setup: Activate the virtual environment (.\.venv\Scripts\Activate.ps1) and install dependencies via pip install -r requirements.txt.", align=WD_ALIGN_PARAGRAPH.LEFT)
    _add_body(doc, "2. Offline Pipeline Execution (Optional Refresh): Place OULAD CSVs inside data/raw/, run python -m src.preprocessing to regenerate data/processed/, and run python -m src.train to retrain models/ and reports/.", align=WD_ALIGN_PARAGRAPH.LEFT)
    _add_body(doc, "3. Launching the Application: Run streamlit run app.py and open http://localhost:8501 in a browser.", align=WD_ALIGN_PARAGRAPH.LEFT)
    _add_body(doc, "4. Navigating EduPredict AI:", align=WD_ALIGN_PARAGRAPH.LEFT, bold=True)
    _add_bullet(doc, "Dashboard: ", "Inspect total analyzed records, 2014J outcome/risk distribution, assessment/VLE engagement charts, and SQLite prediction logs.")
    _add_bullet(doc, "Dataset Explorer: ", "Verify raw OULAD table schemas, missing/duplicate statistics, foreign-key relationships, and full 10-part EDA tabs.")
    _add_bullet(doc, "Student Prediction: ", "Fill the 4-section form (or load an anonymized 2014J preset), click Predict Academic Outcome & Risk, view TreeSHAP explanations, or score a CSV batch (max 5 MB / 5,000 rows).")
    _add_bullet(doc, "Academic Risk Analysis: ", "Filter predictions by course, predicted outcome, risk tier, or search query, and export filtered CSVs.")
    _add_bullet(doc, "Model Performance & Explainable AI: ", "Compare Logistic Regression, Random Forest, and Gradient Boosting metrics, confusion matrices, and global/local SHAP charts.")
    _add_bullet(doc, "Reports: ", "Download academic PDF reports, CSV prediction histories, and analytical PNG charts.")

    doc.add_page_break()

    # Appendix B: Additional Screenshots
    _add_heading(doc, "APPENDIX B: SCREENSHOTS", level=0)
    _add_body(
        doc,
        "This appendix provides supplementary empirical EDA and SHAP explainability figures "
        "produced by EduPredict AI from the actual OULAD dataset.",
    )
    appendix_figs = [
        (SCREENSHOTS_DIR / "ui_01_dashboard.png", "Figure B.1: Live EduPredict AI Streamlit Dashboard (KPIs and 2014J Cohort Charts)"),
        (SCREENSHOTS_DIR / "ui_02_student_prediction.png", "Figure B.2: Live Student Prediction Interface (36-Feature Form, Probability Gauge & Risk Tier)"),
        (SCREENSHOTS_DIR / "ui_03_risk_analysis.png", "Figure B.3: Live Academic Risk Analysis Module (Filters, Disclaimers & Risk KPIs)"),
        (SCREENSHOTS_DIR / "ui_04_explainable_ai.png", "Figure B.4: Live Explainable AI (TreeSHAP) View in Streamlit"),
        (SCREENSHOTS_DIR / "eda_01_demographics.png", "Figure B.5: OULAD Student Demographic Distributions (n = 32,593)"),
        (SCREENSHOTS_DIR / "eda_03_courses_presentations.png", "Figure B.6: Enrollment Distribution by Module and Presentation"),
        (SCREENSHOTS_DIR / "eda_05_assessment_scores.png", "Figure B.7: Assessment Score Histogram and Box Plot by Assessment Type"),
        (SCREENSHOTS_DIR / "eda_08_prev_attempts_vs_outcome.png", "Figure B.8: Final Outcome Proportion by Previous Module Attempts"),
        (SCREENSHOTS_DIR / "eda_09_performance_and_correlation.png", "Figure B.9: Mean Score by Outcome and Non-ID Correlation Matrix"),
        (SCREENSHOTS_DIR / "eda_10_missing_patterns.png", "Figure B.10: Missing Value Patterns Across All OULAD Tables"),
        (SCREENSHOTS_DIR / "shap_summary_withdrawn.png", "Figure B.11: SHAP Summary Beeswarm Plot — Withdrawn Outcome"),
        (SCREENSHOTS_DIR / "shap_local_waterfall.png", "Figure B.12: Native SHAP Local Waterfall Plot for High-Risk Observation"),
    ]
    for path, cap in appendix_figs:
        _add_figure(doc, path, cap, width_inches=5.2)

    doc.add_page_break()

    # Appendix C: Code Excerpts
    _add_heading(doc, "APPENDIX C: CORE PIPELINE CODE EXCERPTS", level=0)
    _add_code_block(
        doc,
        "C.1 Database Schema (database/schema.sql)",
        (BASE_DIR / "database" / "schema.sql").read_text(encoding="utf-8"),
    )
    _add_code_block(
        doc,
        "C.2 Academic Risk Stratification (src/predict.py)",
        "LOW_RISK_MAX_PROB = 0.35\n"
        "MEDIUM_RISK_MAX_PROB = 0.60\n\n"
        "def classify_academic_risk(class_probabilities: dict[str, float]) -> tuple[str, float]:\n"
        "    unfavorable_prob = float(\n"
        "        class_probabilities.get('Fail', 0.0) + class_probabilities.get('Withdrawn', 0.0)\n"
        "    )\n"
        "    unfavorable_prob = min(max(unfavorable_prob, 0.0), 1.0)\n"
        "    if unfavorable_prob < LOW_RISK_MAX_PROB:\n"
        "        return 'Low Risk', round(unfavorable_prob, 4)\n"
        "    if unfavorable_prob < MEDIUM_RISK_MAX_PROB:\n"
        "        return 'Medium Risk', round(unfavorable_prob, 4)\n"
        "    return 'High Risk', round(unfavorable_prob, 4)\n",
    )

    OUTPUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT_DOCX)
    return OUTPUT_DOCX


if __name__ == "__main__":
    out_path = build_report()
    print(f"Generated DOCX: {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"Abstract word count: {len(ABSTRACT_TEXT.split())}")
