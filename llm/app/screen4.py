"""Screen 4 - Lane owner: act on forwarded findings (C1, C5; workflow step 7; B2, B3).

The owner of a lane (original reader, image import team, ...) sees the open
findings of that lane, records a decision and resolves them. A case becomes
closed when its last finding is resolved (core/workflow.resolve_finding).
Screen 4 never shows score, rank or queue/random share (reveal_view).
For findings that can need an addendum: decision, catalogue (U8, B4) and draft (U10, B5).
The B4/B5 answers are saved with the finding (finding["owner_review"]).
Look: shared ui.py helpers, as on screen 1 (section titles, tables, type and status colours).
"""
import html
from datetime import datetime
from difflib import SequenceMatcher

import streamlit as st

from core import cases as store
from core import workflow as wf
from screen1 import LANE_OWNERS, _exam_name
from screen2 import _date, report_box

try:
    import ui                      # when run by streamlit (app/ is on the path)
except ImportError:                # when imported as app.screen4 (tests)
    from app import ui

# Owner decisions and the finding types that can need an addendum: core/cases.py
# (screen 1 counts the same decisions)
ADDENDUM_WRITTEN = store.ADDENDUM_WRITTEN
DECISIONS = store.OWNER_DECISIONS
ADDENDUM_LANES = store.ADDENDUM_LANES

# Same flag colours as the finding cards on screen 1
FLAG_STYLE = {
    "urgent": ("#FBEAEA", "#9B3A33"),
    "learning": ("#E5EBF3", "#3E5878"),
    "significance": ("#EEF1F5", "#4A5568"),
}

CARD_CSS = """<style>
.qa-f-top {display:flex; align-items:center; gap:8px; flex-wrap:wrap;}
.qa-f-id {font-size:0.78rem; font-weight:600; color:#6B7787; letter-spacing:0.06em; text-transform:uppercase;}
.qa-f-tag {font-size:0.8rem; font-weight:600; border-radius:4px; padding:2px 8px; white-space:nowrap;}
.qa-f-flag {font-size:0.75rem; font-weight:600; border-radius:999px; padding:1px 8px; white-space:nowrap;}
.qa-f-exam {font-size:1.15rem; font-weight:650; color:#1B2433; margin:0.4rem 0 0.1rem 0; line-height:1.25;}
.qa-f-sub {font-size:0.85rem; color:#6B7787;}
</style>"""


def _items(cases: list[dict], lane: str, status: str) -> list[tuple[dict, dict]]:
    return [(c, f) for c in cases if c["status"] in {"forwarded", "closed"}
            for f in c["findings"] if f["lane"] == lane and f["owner_status"] == status]


def _flag(text: str, kind: str) -> str:
    bg, fg = FLAG_STYLE[kind]
    return f"<span class='qa-f-flag' style='background:{bg};color:{fg}'>{html.escape(text)}</span>"


def _card_head(view: dict, f: dict) -> str:
    """Finding ID, finding type and flags on one line; the examination as title; the exam date."""
    bg, fg = ui.TYPE_COLORS.get(f["lane"], ("#EEF1F5", "#4A5568"))
    flags = []
    if f["urgent"]:
        flags.append(_flag("Urgent", "urgent"))
    if f["learning_case"]:
        flags.append(_flag("Learning case", "learning"))
    if f["significance"]:
        flags.append(_flag(f["significance"].replace("_", " ").capitalize(), "significance"))
    return (f"<div class='qa-f-top'><span class='qa-f-id'>{html.escape(f['finding_id'])}</span>"
            f"<span class='qa-f-tag' style='background:{bg};color:{fg}'>{html.escape(store.LANES[f['lane']])}</span>"
            + "".join(flags) + "</div>"
            f"<div class='qa-f-exam'>{html.escape(_exam_name(view['exam_type']))}</div>"
            f"<div class='qa-f-sub'>Exam {html.escape(_date(view['exam_date']))}</div>")


def finding_card(case: dict, f: dict, lane: str) -> None:
    view = store.reveal_view(case)

    with st.container(border=True):
        st.html(_card_head(view, f))
        rows = [("What and where", f["what_where"])]
        if f["message_to_owner"]:
            rows.append(("Message from the reviewer", f["message_to_owner"]))
        ui.facts(rows)
        with st.expander("Report"):
            report_box(view["report_text"])

        # Urgent: the original reader is contacted the same day and the contact documented (B3, section 4)
        contact = f.get("contact")
        if f["urgent"]:
            if contact:
                when = datetime.fromisoformat(contact["at"]).strftime("%d %b %Y, %H:%M")
                st.success(f"Contact documented: {store.CONTACT_METHODS[contact['method']]}, {when} UTC")
            else:
                st.warning("Urgent: the original reader must be contacted the same day, "
                           "and the contact documented before the finding can be resolved.")
                m, mb = st.columns([3, 1], vertical_alignment="bottom")
                method = m.selectbox("How was the original reader contacted?", list(store.CONTACT_METHODS),
                                     format_func=store.CONTACT_METHODS.get, index=None,
                                     placeholder="Select", key=f"cm_{f['finding_id']}")
                if mb.button("Document contact", disabled=method is None, key=f"cb_{f['finding_id']}"):
                    full = store.get_case(case["case_id"])
                    try:
                        wf.document_urgent_contact(full, f["finding_id"], method, by=LANE_OWNERS[lane])
                        store.save_case(full)
                        st.rerun()
                    except wf.WorkflowError as e:
                        st.error(str(e))

        blocked = f["urgent"] and not contact
        if lane in ADDENDUM_LANES:
            addendum_steps(view, case, f, lane, blocked)
            return

        a, b = st.columns([3, 1], vertical_alignment="bottom")
        decision = a.selectbox("Decision", DECISIONS[lane], index=None,
                               placeholder="Select a decision", key=f"dec_{f['finding_id']}")
        if b.button("Resolve", type="primary", disabled=decision is None or blocked,
                    key=f"res_{f['finding_id']}", width="stretch"):
            _resolve(case, f, lane, decision)


def _resolve(case: dict, f: dict, lane: str, decision: str, review: dict | None = None) -> None:
    """Record the owner's decision (and the B4/B5 record); the case closes when its last finding is resolved."""
    full = store.get_case(case["case_id"])
    try:
        wf.resolve_finding(full, f["finding_id"], decision, by=LANE_OWNERS[lane], review=review)
        store.save_case(full)
        st.session_state["flash"] = (f"{f['finding_id']} resolved"
                                     + (f" · {full['case_id']} closed" if full["status"] == "closed" else ""))
        st.rerun()
    except wf.WorkflowError as e:
        st.error(str(e))


# --- B4 and B5: decision, catalogue, draft (screen 4, steps 1 to 3) ---------------------
# The answers are kept on screen until the finding is resolved, then saved with it as
# finding["owner_review"] (wf.owner_review, B4 section 7 and B5 section 6).

# Step 2: when to choose each catalogue category (B4, section 4); the list itself is store.ADDENDUM_CATEGORIES
CATEGORY_HELP = {
    "Pathology correlation": "reports a biopsy or pathology result, or whether it agrees with the imaging",
    "Laterality": "corrects the side of a finding, an organ or the examination",
    "Dictation": "corrects a wording or speech-recognition error whose intended meaning was clear",
    "Correction": "corrects or withdraws medical content other than the side: a finding, a measurement, "
                  "a level, the impression, the exam or the date",
    "Comparison with prior study": "adds a comparison with a prior or outside study",
    "Clinical information": "takes into account clinical or laboratory information that arrived after signing",
    "Added finding": "adds a finding or interpretation the report did not mention, without saying the report was wrong",
    "Recommendation": "only adds or changes a recommendation or follow-up",
    "Communication": "only documents that results were communicated: who, when, how",
    "Attending agreement": "only states that the attending reviewed the report and agrees",
    "Technique or protocol": "concerns contrast, sequences or technical quality",
    "Exam or patient data": "corrects the exam, patient, accession or order details",
    "Administrative": "concerns billing, scheduling or a system error",
    "Images reprocessed": "adds reconstructions or images without new findings",
    "Other": "none of the above, write a short label of your own",
}
CATEGORY_RULES = [
    "Content before communication or recommendation: if content changes, choose the content reason.",
    "A side correction is always \"Laterality\".",
    "Wording error with clear meaning → \"Dictation\". Medical content changes → \"Correction\".",
    "The report said something wrong → \"Correction\". The addendum adds something the report did not "
    "mention → \"Added finding\".",
    "A prior study, pathology result or clinical information that arrived after signing → choose that "
    "reason, even if the impression changes.",
]
# "Available at signing" (B4, section 3a): from a system source, asked without suggestion, or hidden
SYSTEM_SOURCE = {"Comparison with prior study": "Prior study in the archive at signing",
                 "Clinical information": "Information entered before signing"}
ASK_READER = {"Added finding", "Correction", "Laterality", "Dictation"}

# Step 3: standard wording per main reason (B5). Empty until the templates are derived and frozen
# on the team PC (B5, section 5); "Other" never gets one. Set the version when they are frozen.
TEMPLATES: dict[str, str] = {}
TEMPLATE_VERSION: str | None = None

YES_NO = ["Yes", "No"]


def _k(f: dict, name: str) -> str:
    return f"b4_{name}_{f['finding_id']}"


def _apply(key: str, value) -> None:
    """Callback: a suggestion is applied only when the reader clicks it (B4, section 6)."""
    st.session_state[key] = value


def _suggestions(view: dict) -> tuple[list[str], list[str]]:
    """Facts the app may suggest (B4, section 6): planned-marker flags of the report, and the
    checklist passages the reviewer confirmed (B4: "suggested from the reviewer's quoted passage";
    passages the reviewer dismissed are not offered). Never a judgment."""
    planned = [fl for fl in view.get("rule_flags", []) if "planned" in fl or "announce" in fl]
    quotes = list(dict.fromkeys(p["quote"] for p in view.get("checklist", [])
                                if p.get("quote") and p.get("reaction") == "confirm"))
    return planned, quotes


def addendum_steps(view: dict, case: dict, f: dict, lane: str, blocked: bool) -> None:
    """Decision first; the catalogue only after "yes"; the draft only after the catalogue is saved."""
    ui.section("Step 1 · Is an addendum needed?", "\"No\" is a normal outcome.")
    needed = st.radio("Is an addendum needed?", YES_NO, index=None, horizontal=True,
                      label_visibility="collapsed", key=_k(f, "needed"))

    if needed == "No":
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        reason = a.selectbox("Reason", list(store.NO_ADDENDUM_REASONS), format_func=store.NO_ADDENDUM_REASONS.get,
                             index=None, placeholder="Select a reason", key=_k(f, "no_reason"))
        other = a.text_input("Your reason", key=_k(f, "no_other")) if reason == "other" else ""
        ready = reason is not None and (reason != "other" or other.strip())
        if b.button("Resolve", type="primary", disabled=not ready or blocked,
                    key=f"res_no_{f['finding_id']}", width="stretch"):
            _resolve(case, f, lane, store.NO_ADDENDUM,
                     wf.owner_review(False, no_reason=reason, no_reason_text=other))
        return
    if needed != "Yes":
        return

    saved = st.session_state.get(_k(f, "saved"))
    if not saved:
        catalogue(view, f)
        return

    cat = saved["catalogue"]
    ui.section("Step 2 · Catalogue (saved)", "Check your answers. \"Edit catalogue\" changes them.")
    yes_no = {True: "Yes", False: "No", None: "–"}
    rows = [("Main reason", cat["main_reason"] + (f" ({cat['own_label']})" if cat["own_label"] else "")),
            ("Second reason", cat["second_reason"] or "–"),
            ("Announced in the report", yes_no[cat["announced"]])]
    if cat["available_at_signing"] is not None:
        rows.append(("Available at signing", yes_no[cat["available_at_signing"]]))
    rows += [("Passage that changes", cat["passage"] or "–"),
             ("Changes patient management", (cat["changes_management"] or "–").capitalize())]
    ui.facts(rows)
    st.button("Edit catalogue", key=f"edit_{f['finding_id']}", on_click=_apply, args=(_k(f, "saved"), None))
    draft_record = draft(f, cat["main_reason"])
    signed = st.checkbox("The addendum is signed in the reporting system", key=_k(f, "signed"))
    if st.button("Resolve: addendum written", type="primary", disabled=not signed or blocked,
                 key=f"res_yes_{f['finding_id']}"):
        _resolve(case, f, lane, ADDENDUM_WRITTEN,
                 wf.owner_review(True, catalogue=cat, suggestions=saved["suggestions"], draft=draft_record))


def catalogue(view: dict, f: dict) -> None:
    """B4 step 2. Judgments start empty and are never suggested; facts are suggested, applied on click."""
    ui.section("Step 2 · Catalogue", "Why is this addendum needed? Used for feedback, not for the ranking.")
    with st.expander("How to choose the main reason"):
        ui.table([{"Category": c, "Choose it when the addendum mainly …": CATEGORY_HELP[c]}
                  for c in store.ADDENDUM_CATEGORIES], widths={"Category": "28%"})
        st.markdown("  \n".join(f"• {r}" for r in CATEGORY_RULES))

    # dropdowns alphabetical with "Other" last (easier to find, and no option is favoured by its position);
    # the help table above keeps the B4 order
    cats = sorted(c for c in store.ADDENDUM_CATEGORIES if c != "Other") + ["Other"]
    main = st.selectbox("Main reason", cats, index=None, placeholder="Select the main reason",
                        key=_k(f, "main"))
    second = st.selectbox("Second reason (optional)", [c for c in cats if c != main], index=None,
                          placeholder="Only if there is a clearly separate second reason", key=_k(f, "second"))
    own = st.text_input("Your own label (a few words)", key=_k(f, "own")) if main == "Other" else ""

    available, available_source = None, None
    if main in SYSTEM_SOURCE:
        available = st.radio(f"{SYSTEM_SOURCE[main]} (system)", YES_NO, index=None, horizontal=True,
                             key=_k(f, "available"),
                             help="From system data where a source exists. Confirm or correct.")
        st.caption("System source not available in the demo: answer yourself.")
        available_source = "reader_no_system_in_demo"
    elif main in ASK_READER:
        available = st.radio("Was the information available at signing?", YES_NO, index=None,
                             horizontal=True, key=_k(f, "available"))
        available_source = "reader"

    planned, quotes = _suggestions(view)
    announced = st.radio("Was this addendum announced in the report?", YES_NO, index=None, horizontal=True,
                         key=_k(f, "announced"),
                         help="For example \"pathology correlation to follow\" or \"addendum to follow\".")
    if planned and announced is None:
        st.button(f"Suggestion: Yes (report flag: {', '.join(planned)})",
                  key=f"sug_ann_{f['finding_id']}", on_click=_apply, args=(_k(f, "announced"), "Yes"))

    passage = st.text_area("Passage that changes", key=_k(f, "passage"),
                           placeholder="Copy the sentence of the report that the addendum changes. "
                                       "Leave empty if the report text does not change.")
    for n, q in enumerate(quotes):
        if not passage:
            st.button(f"Use the passage the reviewer confirmed: \"{q}\"",
                      key=f"sug_pass_{f['finding_id']}_{n}", on_click=_apply, args=(_k(f, "passage"), q))

    management = st.radio("Does it change patient management? (optional)", ["Yes", "No", "Unsure"],
                          index=None, horizontal=True, key=_k(f, "management"))

    missing = [name for name, ok in (
        ("main reason", main is not None),
        ("own label", main != "Other" or own.strip()),
        ("available at signing", available is not None or main not in set(SYSTEM_SOURCE) | ASK_READER),
        ("announced in the report", announced is not None),
    ) if not ok]
    if missing:
        st.caption("Still needed: " + ", ".join(missing) + ".")
    if st.button("Save catalogue", type="primary", disabled=bool(missing), key=f"save_cat_{f['finding_id']}"):
        st.session_state[_k(f, "saved")] = {
            "catalogue": {
                "main_reason": main, "second_reason": second, "own_label": own.strip() or None,
                "available_at_signing": None if available is None else available == "Yes",
                "available_source": available_source,
                "announced": announced == "Yes", "passage": passage.strip() or None,
                "changes_management": management.lower() if management else None,
            },
            # B4 section 7: what was suggested, and whether the reader applied it
            "suggestions": {
                "announced": {"suggested": bool(planned), "applied": bool(planned) and announced == "Yes"},
                "passage": {"suggested": quotes, "applied": passage.strip() in quotes},
            },
        }
        st.rerun()


def draft(f: dict, main_reason: str) -> dict:
    """B5 step 3: standard wording for the main reason, never content. The reader writes the rest.
    Returns the B5 record: template and version, used or discarded, share of the template kept.
    The addendum text itself is not stored."""
    ui.section("Step 3 · Addendum draft", "Write the addendum in your own words, then copy it "
                                         "into the reporting system and sign it there.")
    template = TEMPLATES.get(main_reason, "")
    key = _k(f, "draft")
    if key not in st.session_state:
        st.session_state[key] = template
    if template:
        st.button("Discard the template", type="tertiary", key=f"discard_{f['finding_id']}",
                  on_click=_apply, args=(key, ""))
    elif main_reason != "Other":
        st.caption(f"No template for \"{main_reason}\" yet. Start with an empty text.")
    text = st.text_area("Addendum", key=key, height=150)
    if text.strip():
        st.caption("Copy to reporting system (copy button at the top right of the box):")
        st.code(text, language=None, wrap_lines=True)

    if not template:
        return {"template": None, "template_version": None, "used": None, "share_kept": None}
    kept = SequenceMatcher(None, template, text).find_longest_match(0, len(template), 0, len(text)).size
    share = round(kept / len(template), 2)
    return {"template": main_reason, "template_version": TEMPLATE_VERSION, "used": share > 0,
            "share_kept": share}


def render(cases: list[dict], lane: str) -> None:
    st.html(CARD_CSS)
    open_items = _items(cases, lane, "open")
    n_urgent = sum(f["urgent"] for _, f in open_items)
    caption = f"{len(open_items)} waiting" + (f" · {n_urgent} urgent" if n_urgent else "") \
              + f" · Owner: {LANE_OWNERS[lane]}"
    ui.section_rule("Open findings", caption)
    if not open_items:
        st.info("Nothing to act on for this finding type.")
    for case, f in sorted(open_items, key=lambda cf: (not cf[1]["urgent"], cf[1]["finding_id"])):
        finding_card(case, f, lane)

    resolved = _items(cases, lane, "resolved")
    if resolved:
        ui.section_divider()
        ui.section_rule("Resolved findings", f"{len(resolved)} acted on for this finding type")
        ui.table(
            [{"Finding": f["finding_id"], "Examination": _exam_name(c["exam_type"]), "Decision": f["owner_decision"],
              "Resolved": _date(f["resolved_at"]), "Case status": ui.status_label(c["status"])}
             for c, f in sorted(resolved, key=lambda cf: cf[1]["resolved_at"] or "", reverse=True)],
            styles={"Case status": ui.status_cell_style,
                    "Decision": lambda v: "color:#15803D;font-weight:600;" if v == ADDENDUM_WRITTEN else ""},
        )