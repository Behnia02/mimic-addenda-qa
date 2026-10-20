"""The frozen reading guideline is committed in docs/; its hash must be the one in the seal (decision record C7, section 8.1)."""
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COPY = ROOT / "docs" / "audit_reading_guideline_v1.0.md"
SEAL = ROOT / "results" / "audit_seal.json"


def sha256_without_crlf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@pytest.mark.skipif(not COPY.exists(), reason="the guideline is not frozen yet")
def test_the_committed_guideline_is_a_frozen_complete_copy():
    text = COPY.read_text(encoding="utf-8")
    assert "@@" not in text
    assert re.search(r"^Version: 1\.0 \(2026-10-20\)\. Frozen on \d{4}-\d{2}-\d{2}\.", text, flags=re.M)
    for part in ("## How to decide the label", "## Decision rules for edge cases", "`also_A`", "pending"):
        assert part in text


@pytest.mark.skipif(not (COPY.exists() and SEAL.exists()), reason="the guideline is not frozen or the sample is not sealed yet")
def test_the_committed_guideline_has_the_sealed_hash():
    assert sha256_without_crlf(COPY) == json.loads(SEAL.read_text(encoding="utf-8"))["guideline_sha256"]
