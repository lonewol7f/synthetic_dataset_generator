"""Write the small text PDFs in tests/fixtures/pdf.

Run: uv run python scripts/make_pdf_fixtures.py
"""

from pathlib import Path

OUT = Path(__file__).parent.parent / "tests" / "fixtures" / "pdf"


def page_stream(lines: list[str]) -> bytes:
    if not lines:
        return b""
    ops = ["BT", "/F1 12 Tf", "72 720 Td", "16 TL"]
    ops += [f"({line}) Tj T*" for line in lines]
    ops.append("ET")
    return "\n".join(ops).encode()


def build_pdf(pages: list[list[str]]) -> bytes:
    """A minimal PDF: catalog, page tree, one Helvetica font, one content stream per page."""
    # Objects 1-3 are the catalog, page tree and font; page i is object 4 + 2i, its content 5 + 2i.
    objects: list[bytes] = []
    offsets: list[int] = []
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, lines in enumerate(pages):
        stream = page_stream(lines)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pump.pdf").write_bytes(
        build_pdf(
            [
                ["The Zephyr Pump moves 40 litres per minute.", "It is made by Harbour Works."],
                ["Replace the filter every 6 months.", "Never run the pump dry."],
            ]
        )
    )
    (OUT / "blank_page.pdf").write_bytes(
        build_pdf([["The Zephyr Pump moves 40 litres per minute."], []])
    )
