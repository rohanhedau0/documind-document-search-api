
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.services.pdf_extractor import extract_text


def test_extract_text_from_pdf(tmp_path):
    pdf_path = tmp_path / "text_sample.pdf"

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)

    # Register Helvetica so the PDF text has a valid font resource.
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_ref = writer._add_object(font)

    resources = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): font_ref,
        })
    })
    page[NameObject("/Resources")] = writer._add_object(resources)

    # Add text to the page.
    stream = DecodedStreamObject()
    stream.set_data(
        b"BT /F1 12 Tf 40 200 Td "
        b"(DocuMind extracts PDF text) Tj ET"
    )
    page[NameObject("/Contents")] = writer._add_object(stream)

    with pdf_path.open("wb") as file:
        writer.write(file)

    pages = extract_text(pdf_path)

    assert len(pages) == 1
    assert pages[0]["page_number"] == 1
    assert "DocuMind extracts PDF text" in pages[0]["text"]
