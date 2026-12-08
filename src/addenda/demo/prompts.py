"""Prompt texts of the LLM step (version 1: revised on the development set of training reports, WP6).

Each prompt asks one narrow question about passages a rule already found, and asks for verbatim quotes and short
values only. The questions shown to the reviewer are written by code from the checklist templates (templates.py),
never by the LLM. Every prompt says that "nothing to raise" is a valid answer, because the checklist must not
invent points.

v1 changes (reading of the v0 runs on the development set, WP6 round 1): concrete "never a point" lists instead of
general advice, because 9-12B models follow lists better than nuance; impression vs findings no longer raises normal,
stable, chronic or age-related findings, or findings the impression states in other words; dictation lists the
ordinary uses of one/none; hedging and recommendation require the quote to hold the uncertain or recommending
words; communication does not raise a finding whose communication is documented, even when a name or time is
hidden; comparison status always needs a quote, and a prior exam with a hidden date counts as done.

The texts are hashed into the run record, so every stored answer can be traced to the exact prompt.
Prompt texts avoid upper-case header labels followed by a colon (the leak guard reads them as report text).
"""
from __future__ import annotations

import hashlib

PROMPTS_VERSION = "prompts-v1"

SYSTEM = (
    "You assist a quality reviewer who reads radiology reports a second time. You only read the text. "
    "You never diagnose, never judge the images, and never say that the report is wrong. "
    "You answer only with JSON that follows the schema you are given. "
    "Every quote must be one continuous piece of a single passage, copied character for character: same words, "
    "same spelling, same capital letters. Do not shorten, paraphrase, combine passages or add '...'. "
    "Never start a quote with a section name such as findings or impression. "
    "If there is nothing to raise, return an empty list. Most reports have nothing to raise: an empty list is the "
    "usual and a good answer."
)

ITEM_INSTRUCTIONS = {
    "dictation": (
        "Dictation software sometimes confuses the words 'one' and 'none'. For each passage below, decide whether "
        "the sentence reads oddly as written and would clearly make more sense with the other word (for example "
        "'there is one pneumothorax' in a report whose impression says the lungs are clear). "
        "Never a point: ordinary counts and quantities ('one view', 'one image', 'one liter', 'one attempt', "
        "'one of the', 'one or more', 'no one'); 'none' meaning that nothing was found or that no prior study "
        "exists ('none seen', 'none identified', 'none of the', or 'none' as the whole comparison entry). "
        "Return a point only where a confusion is plausible: 'quote' is the words of the same sentence around the "
        "word, at least three words, and 'word' is the word as it appears ('one' or 'none')."
    ),
    "impression_findings": (
        "Compare the findings with the impression. The impression is a short summary: it does not repeat every "
        "finding and it often uses other words. Return a point only in these two cases. "
        "(a) kind 'missing_in_impression': the findings describe an abnormal finding that is new, worse, large or "
        "otherwise important for the referring clinician, and the impression does not mention that finding in any "
        "wording. Quote the finding from the findings. "
        "(b) kind 'unsupported_in_impression': the impression states a specific abnormal finding, measurement or "
        "side that the findings do not describe at all. Quote it from the impression. "
        "Never a point: normal or negative statements ('no', 'without', 'normal', 'unremarkable', 'intact', "
        "'clear'); findings described as unchanged, stable, chronic, old, again seen or similar to a prior study, "
        "unless the text also says new, increased or worse; age-related, involutional or degenerative changes; "
        "technique, image quality or positioning; recommendations; a finding the impression already states in "
        "other words (for example 'small left pleural effusion' in the findings and 'left effusion' in the "
        "impression); a summary such as 'no acute findings' when the findings describe nothing acute. "
        "Never return two points about the same finding."
    ),
    "hedging": (
        "The passages below come from the impression and contain uncertain wording (for example 'possible', "
        "'cannot exclude', 'may represent'). Return a point only where the uncertainty leaves it unclear what the "
        "radiologist concluded or what the clinician should do. "
        "Never a point: a standard expression that still states a conclusion ('likely atelectasis', 'probably "
        "benign', 'most likely', 'consistent with'); a short differential that comes with a recommendation; a "
        "standard assessment category. "
        "'quote' is the whole uncertain statement as written, with what it is about and the uncertain words "
        "themselves."
    ),
    "recommendation": (
        "The passages below contain a recommendation. Return a point only where it is unclear what should be done "
        "or when (for example 'follow-up recommended' with no exam and no time frame). "
        "Never a point: a recommendation that names what to do and a time, a condition or a guideline (for example "
        "'follow-up CT in 3 months', 'ultrasound if symptoms persist', 'per guideline follow-up'); a time or date "
        "hidden by anonymization (shown as underscores or brackets). "
        "'quote' is the recommendation as written, including the recommending words (recommend, suggest, advise, "
        "follow-up, consider, correlation)."
    ),
    "communication": (
        "The passages below either describe a finding that is often urgent, or mention that findings were "
        "discussed or communicated. Return a point only when a passage describes an urgent finding as present "
        "(not negated, not chronic, not unchanged) and no passage documents that it was discussed with, called "
        "to, or communicated to a clinician. "
        "Never a point: a finding whose communication is documented in any passage, even when the name or the time "
        "is hidden by anonymization (shown as underscores or brackets); routine notes that results go to the "
        "patient or the referring office. "
        "'quote' is the urgent finding as written."
    ),
}

REPORT_DATA_INSTRUCTIONS = {
    "clinical_history": (
        "The passage is the clinical history or indication of a radiology report. Classify it by what it says, "
        "not by its length. 'brief' when it gives only a reason, a symptom or a body part (for example 'pain', "
        "'trauma', 'cough', 'eval', 'rule out pneumonia'). 'sufficient' when it also gives context for the "
        "clinical question, such as relevant history, duration, a prior result or the reason for concern. Ignore "
        "imaging findings. 'quote' is the words you based this on, copied exactly."
    ),
    "comparison_status": (
        "The passage is the comparison section of a radiology report. Classify it: 'done' when it names a prior "
        "study (a prior exam or a date counts, even when the date is hidden by anonymization as underscores); "
        "'none' when it says none, no prior or not available; 'pending' when prior studies are expected or will be "
        "compared later; 'requested' when prior studies were asked for; 'not_stated' only when the passage says "
        "nothing about prior studies. 'quote' is required for every value except 'not_stated': copy the words "
        "that show the value exactly, for example 'None' or the prior exam."
    ),
    "contrast_stated": (
        "Use the exam name and the technique passage of a radiology report. Classify whether the text states that "
        "contrast was given: 'with' when contrast was given (an exam name with and without contrast counts as "
        "'with'); 'without' when it states no contrast, or that planned contrast was not given; 'not_stated' when "
        "neither the exam name nor the passage says. Do not infer it from the type of exam. 'quote' is the "
        "technique words you based this on, copied exactly, or empty if the exam name alone states it."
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
