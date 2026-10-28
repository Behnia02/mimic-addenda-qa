"""The frozen stage-2 reading guideline is committed in docs/; its hash must be the one in the stage-2 seal (decision record C7, section 8.1)."""
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COPY = ROOT / "docs" / "audit_stage2_guideline_v1.0.md"
SEAL = ROOT / "results" / "audit_stage2_seal.json"


def sha256_without_crlf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@pytest.mark.skipif(not COPY.exists(), reason="the stage-2 guideline is not frozen yet")
def test_the_committed_stage2_guideline_is_a_frozen_complete_copy():
    text = COPY.read_text(encoding="utf-8")
    assert "@@" not in text
    assert re.search(r"^Version: 1\.0\. Frozen on \d{4}-\d{2}-\d{2}\.", text, flags=re.M)
    for part in ("## Question 1: `q1_announced`", "## Question 2: `q2_planned`", "## Decision rules for edge cases",
                 "## Reading procedure: two parts", "`mixed`"):
        assert part in text


@pytest.mark.skipif(not (COPY.exists() and SEAL.exists()), reason="the guideline is not frozen or the sample is not sealed yet")
def test_the_committed_stage2_guideline_has_the_sealed_hash():
    assert sha256_without_crlf(COPY) == json.loads(SEAL.read_text(encoding="utf-8"))["guideline_sha256"]
