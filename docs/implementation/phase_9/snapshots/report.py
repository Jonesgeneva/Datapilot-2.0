"""Phase 9 — legacy entry point. The report is now produced by server/reportgen.py (escaped, CSP-protected, with charts)."""
from __future__ import annotations

from server import reportgen


def build(s) -> str:
    """Default report (all sections) as one self-contained HTML document."""
    return reportgen.default_html(s)
