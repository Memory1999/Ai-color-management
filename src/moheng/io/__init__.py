"""File reading and CMYK TIFF export."""

from moheng.io.export import export_cmyk_tiff
from moheng.io.load import inspect_document, load_page
from moheng.io.sniff import detect

__all__ = [
    "detect",
    "inspect_document",
    "load_page",
    "export_cmyk_tiff",
]
