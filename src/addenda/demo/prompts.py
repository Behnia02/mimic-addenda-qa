"""Prompt texts of the LLM step (version 0: first draft, refined on development reports in WP6).

Each prompt asks one narrow question about passages a rule already found, and asks for verbatim quotes and short
values only. The questions shown to the reviewer are written by code from the checklist templates (templates.py),
never by the LLM. Every prompt says that "nothing to raise" is a valid answer, because the checklist must not
invent points.

The texts are hashed into the run record, so every stored answer can be traced to the exact prompt.
Prompt texts avoid upper-case header labels followed by a colon (the leak guard reads them as report text).
"""
from __future__ import annotations

import hashlib

PROMPTS_VERSION = "prompts-v0"

SYSTEM = (
    "You assist a quality reviewer who reads radiology reports a second time. You only read the text. "
    "You never diagnose, never judge the images, and never say that the report is wrong. "
    "You answer only with JSON that follows the schema you are given. "
    "Every quote must be copied character for character from the passages you are given: same words, same "
    "spelling, same capital letters. Do not shorten, paraphrase or combine passages. "
    "If there is nothing to raise, return an empty list. An empty list is a good answer when nothing applies."
)

ITEM_INSTRUCTIONS = {
    "dictation": (
        "Dictation software sometimes confuses the words 'one' and 'none'. For each passage below, decide whether "
        "the other word would make clearly more sense in the sentence (for example 'there is one pneumothorax' in "
        "a report whose impression says the lungs are clear). Ordinary uses such as 'one view', 'one of the', "
        "'none' in a list of absent findings are not a concern. Return a point only where a confusion is "
        "plausible: 'quote' is the part of the passage that contains the word (at least two words), 'word' is the "
        "word as it appears ('one' or 'none')."
    ),
    "impression_findings": (
        "Compare the findings with the impression. Return a point when (a) the findings describe something that "
        "a referring clinician would need to know and the impression does not mention it at all "
        "(kind 'missing_in_impression', quote from the findings), or (b) the impression states something that "
        "the findings do not describe (kind 'unsupported_in_impression', quote from the impression). "
        "Normal findings, incidental details already summarised, and different wording of the same finding are "
        "not points."
    ),
    "hedging": (
        "The passages below come from the impression and contain uncertain wording (for example 'possible', "
        "'cannot exclude', 'may represent'). Return a point only where the uncertainty leaves it unclear what the "
        "clinician should do or what the radiologist concluded. A hedge with a clear recommendation or a clear "
        "differential is not a point. 'quote' is the uncertain phrase as written."
    ),
    "recommendation": (
        "The passages below contain a recommendation. Return a point only where it is unclear what should be done "
        "or when (for example 'follow-up recommended' with no exam and no time frame). A recommendation that names "
        "what to do, or that is standard wording with an implied action, is not a point. 'quote' is the "
        "recommendation as written."
    ),
    "communication": (
        "The passages below either describe a finding that is often urgent, or mention that findings were "
        "discussed or communicated. Return a point when an urgent finding is described and no communication to "
        "the referring clinician is documented, or when a communication is mentioned without who was told or "
        "when. 'quote' is the finding or the communication sentence as written."
    ),
}

REPORT_DATA_INSTRUCTIONS = {
    "clinical_history": (
        "The passage is the clinical history or indication of a radiology report. Classify it: 'brief' when it "
        "gives only a reason or a body part (for example 'pain', 'trauma', 'eval') without symptoms, duration or "
        "the clinical question; 'sufficient' when it states the clinical question or relevant history. "
        "'quote' is the passage part you based this on."
    ),
    "comparison_status": (
        "The passage is the comparison section of a radiology report. Classify it: 'done' when a prior study was "
        "compared; 'none' when it says there is no prior study; 'pending' when prior studies are expected or will "
        "be compared later; 'requested' when prior studies were asked for; 'not_stated' when it does not say. "
        "'quote' is the passage part you based this on (empty only for 'not_stated')."
    ),
    "contrast_stated": (
        "Use the exam name and the technique passage of a radiology report. Classify whether the text states the "
        "use of contrast: 'with', 'without' or 'not_stated'. Do not infer it from the type of exam. 'quote' is the "
        "technique passage part you based this on, or empty if the exam name alone states it."
    ),
}


def prompt_hash(*texts: str) -> str:
    return hashlib.sha256("\n\n".join(texts).encode("utf-8")).hexdigest()[:12]


def prompt_versions() -> dict:
    """Hash of every prompt, stored in each case's run record."""
    out = {f"item:{k}": prompt_hash(SYSTEM, v) for k, v in ITEM_INSTRUCTIONS.items()}
    out.update({f"report_data:{k}": prompt_hash(SYSTEM, v) for k, v in REPORT_DATA_INSTRUCTIONS.items()})
    out["version"] = PROMPTS_VERSION
    return out
