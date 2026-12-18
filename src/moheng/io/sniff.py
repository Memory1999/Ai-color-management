"""Identify a file from its magic bytes, not its extension."""

from __future__ import annotations


def detect(path: str) -> str:
    """Return jpeg, png, tiff, psd, pdf, or unknown."""

    with open(path, "rb") as handle:
        header = handle.read(1024)
    if header.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if header.startswith(b"\x89PNG"):
        return "png"
    if header.startswith(b"II*\x00") or header.startswith(b"MM\x00*"):
        return "tiff"
    if header.startswith(b"8BPS"):
        return "psd"
    # Some exports put a BOM or a blank line before the %PDF header.
    probe = header.lstrip(b"\xef\xbb\xbf\x00\r\n\t ")
    if probe.startswith(b"%PDF") or header.startswith(b"%PDF"):
        return "pdf"
    return "unknown"
