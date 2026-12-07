"""Automated verification of EduPredict AI Major Project DOCX report formatting."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

from config import APP_CONFIG

DOCX_PATH: Path = APP_CONFIG.paths.report_dir / "EduPredict_AI_Major_Project_Report.docx"


def test_major_project_docx_matches_jecrc_sample_specification() -> None:
    """Verify A4 geometry, margins, fonts, Abstract, captions, and JECRC structure."""
    assert DOCX_PATH.is_file() and DOCX_PATH.stat().st_size > 500_000

    doc = Document(str(DOCX_PATH))
    assert len(doc.sections) == 2

    sec0, sec1 = doc.sections
    for sec in (sec0, sec1):
        assert round(sec.page_width.mm, 1) == 210.0
        assert round(sec.page_height.mm, 1) == 297.0
        assert round(sec.left_margin.inches, 2) == 1.5
        assert round(sec.right_margin.inches, 2) == 1.0
        assert round(sec.top_margin.inches, 2) == 1.0
        assert round(sec.bottom_margin.inches, 2) == 1.0

    assert sec0.different_first_page_header_footer is True
    assert sec0._sectPr.find(qn("w:pgNumType")).attrib[qn("w:fmt")] == "lowerRoman"
    assert sec1._sectPr.find(qn("w:pgNumType")).attrib[qn("w:fmt")] == "decimal"

    full_text = "\n".join(p.text for p in doc.paragraphs)
    for required_section in (
        "MAJOR PROJECT REPORT",
        "Session: 2025–26",
        "DECLARATION",
        "CERTIFICATE",
        "(Project Guide Signature)",
        "(HOD Signature)",
        "(Dean Signature)",
        "Dean, School of Engineering",
        "ACKNOWLEDGEMENT",
        "ABSTRACT",
        "TABLE OF CONTENTS",
        "LIST OF TABLES",
        "LIST OF FIGURES",
        "LIST OF ABBREVIATIONS",
        "CHAPTER 1: INTRODUCTION",
        "CHAPTER 2: LITERATURE REVIEW / ANALYSIS",
        "CHAPTER 3: SYSTEM DESIGN",
        "CHAPTER 4: IMPLEMENTATION",
        "CHAPTER 5: TESTING & RESULTS",
        "CHAPTER 6: CONCLUSION & FUTURE WORK",
        "BIBLIOGRAPHY / REFERENCES",
        "APPENDIX A: USER MANUAL",
        "APPENDIX B: SCREENSHOTS",
        "APPENDIX C: CORE PIPELINE CODE EXCERPTS",
    ):
        assert required_section in full_text, f"Missing section/text: {required_section}"

    # Verify Abstract: 16pt Bold+Italic heading, 2 blank lines, Italic body, Keywords
    abs_idx = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "ABSTRACT")
    abs_heading = doc.paragraphs[abs_idx]
    assert abs_heading.runs[0].font.name == "Times New Roman"
    assert abs_heading.runs[0].font.size.pt == 16.0
    assert abs_heading.runs[0].bold is True
    assert abs_heading.runs[0].italic is True
    assert doc.paragraphs[abs_idx + 1].text == ""
    assert doc.paragraphs[abs_idx + 2].text == ""
    abs_body = doc.paragraphs[abs_idx + 3]
    assert 150 <= len(abs_body.text.split()) <= 200
    assert abs_body.runs[0].italic is True
    assert any(p.text.startswith("Keywords:") for p in doc.paragraphs)

    # Verify Figure & Table captions use Garamond 10pt Bold Centered
    caption_paras = [
        p
        for p in doc.paragraphs
        if re.match(r"^(Figure|Table)\s+[0-9B]+\.[0-9]+:", p.text.strip())
    ]
    assert len(caption_paras) >= 20
    for cap in caption_paras:
        assert cap.alignment == WD_ALIGN_PARAGRAPH.CENTER
        assert cap.runs[0].font.name == "Garamond"
        assert cap.runs[0].font.size.pt == 10.0
        assert cap.runs[0].bold is True

    # Verify all candidate/faculty fields are populated and zero placeholders remain
    for expected_name in (
        "Ashish Kumar Sharma",
        "23BCON1755",
        "Vibhav Dadhich",
        "Teaching Assistant",
        "Dr. Bhavna Sharma",
        "Naveen Hemrajani",
    ):
        assert expected_name in full_text, f"Missing populated detail: {expected_name}"
    for stale_placeholder in ("[Student", "[Guide", "[Head", "[Dean", "[Submission", "[Registration"):
        assert stale_placeholder not in full_text, f"Unresolved placeholder: {stale_placeholder}"

    # Verify embedded logo + 8 diagrams + 6 Chapter 5 figures + 12 Appendix B screenshots
    assert len(doc.inline_shapes) == 27
    assert len(doc.tables) >= 16
