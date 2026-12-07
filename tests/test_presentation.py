"""Automated verification of EduPredict AI 25-slide Major Project Presentation."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation

from config import APP_CONFIG

PPTX_PATH: Path = (
    APP_CONFIG.paths.documentation_dir
    / "presentation"
    / "EduPredict_AI_Major_Project_Presentation.pptx"
)


def test_presentation_exists_has_25_slides_and_times_new_roman() -> None:
    """Verify 25-slide editable PPTX uses Times New Roman everywhere and has notes."""
    assert PPTX_PATH.is_file() and PPTX_PATH.stat().st_size > 100_000

    prs = Presentation(str(PPTX_PATH))
    assert len(prs.slides) == 25

    fonts_used: set[str] = set()
    image_count = 0
    table_count = 0

    for idx, slide in enumerate(prs.slides, start=1):
        assert slide.has_notes_slide, f"Slide {idx} missing speaker notes"
        notes_text = slide.notes_slide.notes_text_frame.text.strip()
        assert len(notes_text) > 40, f"Slide {idx} speaker notes too short"

        for p in slide.notes_slide.notes_text_frame.paragraphs:
            for r in p.runs:
                if r.font.name:
                    fonts_used.add(r.font.name)

        for shape in slide.shapes:
            right_in = (shape.left + shape.width) / 914400.0
            bottom_in = (shape.top + shape.height) / 914400.0
            assert right_in <= 13.35, f"Slide {idx} right overflow: {right_in}"
            assert bottom_in <= 7.52, f"Slide {idx} bottom overflow: {bottom_in}"

            if shape.shape_type == 13:
                image_count += 1
            if shape.has_table:
                table_count += 1
                for row in shape.table.rows:
                    for cell in row.cells:
                        for p in cell.text_frame.paragraphs:
                            for r in p.runs:
                                if r.font.name:
                                    fonts_used.add(r.font.name)
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    for r in p.runs:
                        if r.font.name:
                            fonts_used.add(r.font.name)

    assert fonts_used == {"Times New Roman"}, f"Unexpected fonts: {fonts_used}"
    assert image_count >= 15
    assert table_count >= 5
