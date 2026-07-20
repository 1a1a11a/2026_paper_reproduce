"""Minimal PDF generator for tests (no third-party PDF writer available).

Builds a single-page PDF with a Helvetica text stream that PyPDF2 can extract.
Keep fixture text simple — parentheses and backslashes must be escaped in PDF
string literals, so the helper does that but avoid exotic characters anyway.
"""

from __future__ import annotations


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def make_pdf_bytes(lines: list[str]) -> bytes:
    """Return bytes of a one-page PDF rendering ``lines`` top-to-bottom."""
    text_ops = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
    for index, line in enumerate(lines):
        if index > 0:
            text_ops.append("T*")
        text_ops.append(f"({_escape(line)}) Tj")
    text_ops.append("ET")
    content = "\n".join(text_ops).encode("latin-1")

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_pos = len(out)
    count = len(objects) + 1
    out += f"xref\n0 {count}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF".encode()
    )
    return bytes(out)


def write_sample_paper(path: str) -> str:
    """Write a small fake systems-paper PDF to ``path`` and return the path."""
    lines = [
        "FastMatMul: A Faster Matrix Multiplication Kernel",
        "Jane Researcher, John Scientist",
        "",
        "Abstract",
        "We present FastMatMul, a CPU kernel that achieves a 2.5x speedup over",
        "the NumPy baseline on 1024x1024 matrix multiplication. Our artifact is",
        "open source and available at https://github.com/example/fastmatmul.",
        "",
        "1 Introduction",
        "Matrix multiplication is a core primitive. We make it faster.",
        "",
        "5 Evaluation",
        "On our benchmark, FastMatMul runs in 40ms versus 100ms for NumPy,",
        "a 2.5x speedup measured with the run_benchmark.py script.",
        "",
        "Reproducibility",
        "Code and instructions: https://github.com/example/fastmatmul",
        "Archived at https://zenodo.org/record/1234567 and arxiv.org/abs/2401.01234.",
    ]
    with open(path, "wb") as handle:
        handle.write(make_pdf_bytes(lines))
    return path
