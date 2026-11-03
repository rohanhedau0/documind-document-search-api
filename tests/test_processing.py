
from app.services.processing import process_pdf


def test_process_pdf_returns_chunks(tmp_path):
    from pypdf import PdfWriter

    pdf_path = tmp_path / "sample.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)

    # A blank PDF has no extractable text, so processing
    # should safely return an empty list.
    with pdf_path.open("wb") as file:
        writer.write(file)

    assert process_pdf(pdf_path) == []
