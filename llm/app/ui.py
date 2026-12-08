"""Shared look of the demo app: top bar, status colours, KPI cards and section titles.
Presentation only: nothing here reads or changes the cases."""
import html

import streamlit as st

NAVY = "#1F3A5F"
MUTED = "#6B7280"

# One colour per status, the same on every screen: (background, text)
# Soft tints with darker text. Similar steps get a paler and a stronger tint of the same
# colour, so they are told apart without solid blocks.
STATUS_STYLE = {                          # muted tones, same families as before
    "pending": ("#ECEEF1", "#5B6472"),     # grey
    "assigned": ("#E5EBF3", "#3E5878"),    # pale blue
    "in_review": ("#DAE2EC", "#2B4566"),   # stronger blue
    "revealed": ("#E8E5EF", "#574C73"),    # purple
    "done": ("#E2ECE5", "#3D6249"),        # pale green
    "forwarded": ("#F1EADC", "#7A5B2E"),   # amber
    "closed": ("#D7E4DB", "#2F5139"),      # stronger green
}

SELECTED_ROW = "background-color: #C9D6EA; font-weight: 600;"
EMPTY = "–"

# One colour per finding type (B2 lanes): (light background, text / line colour).
# Cards use the stronger colour as a thin top line; the "Finding type" table cell
# uses the background with bold text in the stronger colour, like the status cells.
TYPE_COLORS = {
    "report_discrepancy": ("#FCEBEA", "#D0534F"),
    "pending_images": ("#E0F4F2", "#2A9D96"),
    "clinical_history_missing": ("#FCF5D9", "#C9A227"),
    "follow_up": ("#FCEFE1", "#D08440"),
    "communication": ("#E4EFF9", "#3C86C2"),
    "planned_correlation": ("#EAF4E3", "#5E9A45"),
}

CSS = f"""
<style>
.block-container {{padding-top: 4rem;}}
.qa-topbar {{background:{NAVY}; color:#fff; border-radius:12px 12px 0 0; padding:1.1rem 1.4rem; display:flex;
  align-items:center; gap:1rem;}}
.qa-topbar .app {{font-weight:700; font-size:1.75rem; line-height:1.15;}}
.qa-topbar .sub {{font-size:0.9rem; opacity:0.8; margin-top:0.25rem;}}
.qa-topbar .demo {{margin-left:auto; font-size:0.74rem; background:rgba(255,255,255,0.14); color:#DCE4F0;
  padding:0.2rem 0.65rem; border-radius:999px; white-space:nowrap;}}
.qa-rolebar {{background:rgba(201,214,234,0.45); border:1px solid rgba(31,58,95,0.2); border-top:none;
  border-radius:0 0 12px 12px; padding:0.55rem 1.4rem; display:flex; align-items:baseline; gap:0.6rem;
  color:{NAVY}; margin-bottom:1.3rem;}}
.qa-rolebar .k {{font-size:0.68rem; letter-spacing:0.08em; text-transform:uppercase; color:#4B6584; font-weight:600;}}
.qa-rolebar .v {{font-size:1.15rem; font-weight:700;}}
.qa-rolebar .p {{font-size:0.9rem; color:#4B6584;}}
.qa-kpis {{display:grid; gap:0.8rem; margin:0.2rem 0 1rem 0;}}
.qa-kpi {{background:#fff; border:1px solid #E3E8EF; border-radius:10px; padding:0.8rem 1rem;}}
.qa-kpi .label {{color:{MUTED}; font-size:0.85rem; line-height:1.25;}}
.qa-kpi .value {{color:#1B2433; font-size:1.9rem; font-weight:600; line-height:1.2; margin-top:0.2rem;}}
.qa-kpi .sub {{color:{MUTED}; font-size:0.78rem; margin-top:0.15rem;}}
.qa-kpi .sub.alert {{color:#B91C1C; font-weight:600;}}
.qa-kpi.zero .value {{color:#B6BDC8;}}
.qa-kpi-head {{display:flex; align-items:baseline; gap:0.6rem; margin:0.4rem 0 0.9rem 0;}}
.qa-kpi-head .t {{font-weight:700; color:{NAVY}; font-size:1.375rem;}}
.qa-kpi-head .c {{color:{MUTED}; font-size:1.05rem;}}
.qa-rings {{display:grid; grid-template-columns:repeat(5, 1fr); gap:1rem; margin-bottom:2rem;}}
.qa-ring {{display:flex; flex-direction:column; align-items:center; text-align:center;}}
.qa-ring .dial {{position:relative; width:7rem; height:7rem;}}
.qa-ring .dial .arc {{position:absolute; inset:0; border-radius:50%;
  -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 9px), #000 calc(100% - 8px));
  mask: radial-gradient(farthest-side, transparent calc(100% - 9px), #000 calc(100% - 8px));}}
.qa-ring .dial .pct {{position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
  font-size:1.4rem; font-weight:700; color:{NAVY};}}
.qa-ring .dial .pct.none {{color:#B6BDC8;}}
.qa-ring .t {{font-size:0.82rem; color:#1B2433; margin-top:0.4rem; line-height:1.25;}}
.qa-ring .n {{font-size:0.74rem; color:{MUTED}; margin-top:0.1rem;}}
.qa-figures {{display:grid; grid-template-columns:repeat(5, 1fr); background:rgba(201,214,234,0.45); border:1px solid rgba(31,58,95,0.2); border-radius:10px;
  margin-bottom:1.6rem;}}
.qa-figure {{padding:0.75rem 0.5rem; text-align:center; border-left:1px solid rgba(31,58,95,0.2);}}
.qa-figure:first-child {{border-left:none;}}
.qa-figure .v {{font-size:1.5rem; font-weight:650; color:{NAVY}; line-height:1.15;}}
.qa-figure .v.none {{color:#B6BDC8;}}
.qa-figure .t {{font-size:0.82rem; color:#1B2433; margin-top:0.2rem;}}
.qa-figure .n {{font-size:0.74rem; color:{MUTED};}}
.qa-facts {{display:grid; grid-template-columns:max-content 1fr; column-gap:1.4rem; row-gap:0.35rem;
  font-size:0.9rem; margin:0.2rem 0 0.8rem 0;}}
.qa-facts .k {{color:{MUTED};}}
.qa-facts .v {{color:#1B2433;}}
.qa-table {{width:100%; border-collapse:separate; border-spacing:0; font-size:0.875rem;
  border:1px solid #E3E8EF; border-radius:8px; overflow:hidden; background:#fff;}}
.qa-table th {{background:#E3E9F2; color:{NAVY}; font-weight:600; border-bottom:1px solid #C9D6EA; text-align:left; padding:0.55rem 0.7rem;}}
.qa-table td {{padding:0.5rem 0.7rem; border-top:1px solid #EEF1F5; color:#1B2433; vertical-align:top;}}
.qa-table td + td {{border-left:1px solid #EEF1F5;}}
.qa-table th + th {{border-left:1px solid #D5DCE6;}}
.qa-table tr:hover td {{background:#F7F9FC;}}
.st-key-selected_case .qa-table {{background:transparent;}}
.st-key-selected_case .qa-table td {{border-color:#E3E8EF;}}
[data-testid="stTabs"] [role="tablist"] {{gap:0; border:1px solid #D5DCE6; border-radius:10px; overflow:hidden;
  background:#fff; box-shadow:0 1px 3px rgba(31,58,95,0.12);}}
[data-testid="stTab"] {{flex:1; display:flex; justify-content:center; margin:0; padding:0.85rem 0; background:#fff;}}
[data-testid="stTab"] p {{font-size:1.08rem; font-weight:650; color:{NAVY};}}
[data-testid="stTab"]:hover {{background:#EEF2F8;}}
[data-testid="stTab"] + [data-testid="stTab"] {{border-left:1px solid #D5DCE6;}}
[data-testid="stTab"][aria-selected="true"] {{background:{NAVY};}}
[data-testid="stTab"][aria-selected="true"] p {{color:#fff;}}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{display:none;}}
.qa-divider {{border:none; border-top:2px solid #D5DCE6; margin:0.4rem 0 1rem 0;}}
[data-testid="stPopoverButton"] {{justify-content:flex-start;}}
[data-testid="stPopoverButton"] > div {{width:100%; justify-content:space-between;}}
[data-testid="stPopoverButton"] > div > div:first-child {{flex:1; display:flex; justify-content:flex-start; text-align:left;}}
[data-testid="stPopoverButton"] p {{text-align:left;}}
.qa-label {{font-size:0.875rem; color:#1B2433; display:flex; align-items:center;}}
[data-testid="stElementContainer"]:has(.qa-label) {{margin-bottom:-0.7rem;}}
.qa-help {{position:relative; display:inline-flex; align-items:center; justify-content:center; width:1rem; height:1rem;
  margin-left:0.35rem; border:1px solid #9AA3AF; border-radius:50%; font-size:0.66rem; color:#6B7280; cursor:help;}}
.qa-help .qa-tip {{visibility:hidden; opacity:0; transition:opacity 0.12s; position:absolute; left:calc(100% + 8px);
  top:50%; transform:translateY(-50%); width:19rem; background:#fff; color:#1B2433; border:1px solid #E3E8EF;
  border-radius:8px; box-shadow:0 4px 14px rgba(27,36,51,0.15); padding:0.55rem 0.75rem; font-size:0.8rem;
  line-height:1.45; text-align:left; z-index:1000; white-space:normal;}}
.qa-help:hover .qa-tip {{visibility:visible; opacity:1;}}
.st-key-selected_case {{border:1px solid rgba(31,58,95,0.25) !important; border-radius:10px; background:transparent;}}
.qa-case-head {{background:#E3E9F2; color:{NAVY}; border-radius:9px 9px 0 0; padding:0.7rem 1rem;
  border-bottom:1px solid rgba(31,58,95,0.25); display:flex; align-items:baseline; gap:0.8rem;}}
[data-testid="stElementContainer"]:has(.qa-case-head) {{margin:-15px -15px 0 -15px;
  width:auto !important; max-width:none !important; align-self:stretch;}}
[data-testid="stElementContainer"]:has(.qa-case-head) > div {{width:100% !important;}}
.qa-case-head .eb {{font-size:1rem; font-weight:650; color:{NAVY}; text-transform:uppercase; letter-spacing:0.04em;}}
.qa-case-head .case {{font-size:1rem; font-weight:600; color:#6A82A0;}}
.qa-hint {{font-size:0.95rem; font-weight:600; color:{NAVY}; margin:0.3rem 0 0 0;}}
.qa-hint-sub {{font-size:0.82rem; color:{MUTED}; margin-bottom:0.2rem;}}
.qa-title {{font-size:1.3rem; font-weight:700; color:{NAVY}; margin:0.8rem 0 0.4rem 0;}}
.qa-status-line {{display:flex; align-items:center; gap:0.7rem; font-size:0.9rem; color:#1B2433; margin:0.2rem 0 0.3rem 0;}}
.qa-status-line .badge {{border-radius:6px; padding:0.15rem 0.6rem; font-weight:600; font-size:0.85rem; white-space:nowrap;}}
.qa-section {{font-size:1.05rem; font-weight:650; color:#1B2433; margin:0.6rem 0 0.1rem 0;}}
.qa-section-caption {{color:{MUTED}; font-size:0.85rem; margin-bottom:0.5rem;}}
.qa-rule {{font-size:1.375rem; font-weight:700; color:{NAVY}; margin:0.6rem 0 0 0; line-height:1.3;
  display:flex; align-items:center;}}
.qa-rule .qa-help {{margin-left:0.5rem; font-weight:400; width:0.85rem; height:0.85rem; font-size:0.58rem;}}
.qa-rule .qa-tip {{width:30rem; font-weight:400; top:-0.4rem; transform:none;}}
.qa-tip .row {{margin:0.15rem 0;}}
.qa-rule-caption {{font-size:0.85rem; color:{MUTED}; margin:0.15rem 0 0.5rem 0;}}
.qa-rule-divider {{border:none; height:2px; background:rgba(31,58,95,0.18); margin:1.6rem 0 0.6rem 0;}}
.qa-types {{display:grid; grid-template-columns:repeat(3, 1fr); gap:0.75rem;}}
.qa-type {{background:#fff; border:1px solid #E3E8EF; border-top:3px solid {NAVY}; border-radius:10px; overflow:hidden;}}
.qa-type .nm {{font-size:1rem; font-weight:600; color:#1B2433; padding:0.6rem 1rem; text-align:center;
  border-bottom:1px solid #EEF1F5;}}
.qa-type .body {{padding:0.6rem 1rem 0.75rem 1rem;}}
.qa-type .pair {{display:grid; grid-template-columns:1fr 1fr;}}
.qa-type .pair div {{text-align:center;}}
.qa-type .pair div + div {{border-left:1px solid #EEF1F5;}}
.qa-type .pair b {{display:block; font-size:1.5rem; color:{NAVY}; line-height:1.3;}}
.qa-type .pair b.g {{color:#15803D;}}
.qa-type .pair b.z {{color:#C2CAD5;}}
.qa-type .pair span {{font-size:0.72rem; color:{MUTED}; text-transform:uppercase; letter-spacing:0.04em;}}
.qa-type .note {{font-size:0.8rem; color:#8A95A5; margin-top:0.85rem; text-align:center; min-height:1.4rem;}}
.qa-pills {{display:grid; grid-template-columns:1fr 1fr; column-gap:0.5rem;}}
.qa-pills > :first-child {{justify-self:end;}}
.qa-pills > :last-child {{justify-self:start;}}
.qa-pill {{display:inline-block; font-size:0.72rem; font-weight:600; border-radius:999px; padding:0.15rem 0.65rem;
  margin:0 0.15rem; white-space:nowrap;}}
.qa-pill.urgent {{background:#FDECEC; color:#B91C1C; border:1px solid #F5C2C2;}}
.qa-pill.oldest {{background:#EEF2F8; color:{NAVY}; border:1px solid #D5DCE6;}}
.qa-reported {{display:flex; align-items:baseline; gap:0.5rem; margin:0.2rem 0 0.1rem 0;}}
[data-testid="stElementContainer"]:has(.qa-reported) {{margin-bottom:-0.6rem;}}
.qa-reported .l {{font-size:0.75rem; color:{MUTED}; text-transform:uppercase; letter-spacing:0.04em;}}
.qa-reported .v {{font-size:0.95rem; font-weight:600; color:#1B2433;}}
.qa-reported .v.none {{color:#8A95A5; font-weight:500;}}
.qa-showing {{font-size:0.8rem; color:{MUTED}; margin:0.1rem 0 0.2rem 0;}}
.qa-unit {{font-size:0.875rem; color:#4A5568;}}
/* day filters of the Findings tracker: white like the other filters (not the grey input colour) */
[class*="_days_compare"] [data-testid="stSelectbox"] div,
[class*="_days_n"] [data-testid="stNumberInputContainer"] {{background-color:#fff !important;}}
</style>
"""


def page_style() -> None:
    st.html(CSS)


APP_NAME = "Report Review Assistant"
APP_TAGLINE = "Second-look review of radiology reports at risk of an addendum"


def top_bar(role: str, detail: str | None = None, demo: bool = True) -> None:
    """Header of every screen: navy band (app name, tagline, demo tag) with the current role in a strip below."""
    tag = "<span class='demo'>Demo · de-identified MIMIC-IV cases</span>" if demo else ""
    extra = f"<span class='p'>· {html.escape(detail)}</span>" if detail else ""
    st.html(f"<div class='qa-topbar'><div><div class='app'>{APP_NAME}</div><div class='sub'>{APP_TAGLINE}</div></div>{tag}</div>"
            f"<div class='qa-rolebar'><span class='k'>Viewing as</span><span class='v'>{html.escape(role)}</span>{extra}</div>")
    # confirmation of the last action, kept across the rerun (a toast followed by st.rerun() is lost)
    if msg := st.session_state.pop("flash", None):
        st.success(msg)

def title(text: str) -> None:
    """Larger section title, for the main blocks of a screen."""
    st.html(f"<div class='qa-title'>{html.escape(text)}</div>")


def section(title: str, caption: str | None = None) -> None:
    """Section title with an optional one-line explanation (same size everywhere)."""
    st.html(f"<div class='qa-section'>{html.escape(title)}</div>"
            + (f"<div class='qa-section-caption'>{html.escape(caption)}</div>" if caption else ""))


def kpi_cards(cards: list[dict], columns: int | None = None) -> None:
    """Row of KPI cards. Each card: label, value, optional sub (text under the value),
    alert (sub in red) and zero (value greyed out). Labels wrap instead of being cut."""
    cols = columns or len(cards)
    items = []
    for c in cards:
        cls = "qa-kpi zero" if c.get("zero") else "qa-kpi"
        sub = ""
        if c.get("sub"):
            sub = f"<div class='sub{' alert' if c.get('alert') else ''}'>{html.escape(str(c['sub']))}</div>"
        items.append(f"<div class='{cls}'><div class='label'>{html.escape(c['label'])}</div>"
                     f"<div class='value'>{html.escape(str(c['value']))}</div>{sub}" + (f"<div class='sub alert'>{html.escape(str(c['flag']))}</div>" if c.get("flag") else "") + "</div>")
    st.html(f"<div class='qa-kpis' style='grid-template-columns:repeat({cols}, minmax(0, 1fr));'>"
            + "".join(items) + "</div>")


def status_label(status: str) -> str:
    return status.replace("_", " ").capitalize()


def status_cell_style(label: str) -> str:
    """Styler function for a column of status labels (e.g. 'In review')."""
    key = label.lower().replace(" ", "_") if isinstance(label, str) else ""
    if key not in STATUS_STYLE:
        return ""
    bg, fg = STATUS_STYLE[key]
    return f"background-color: {bg}; color: {fg}; font-weight: 600;"


def days_text(days: float | None) -> str:
    """'today', '1 day', '3 days' for a number of days."""
    if days is None:
        return ""
    d = int(days)
    return "today" if d == 0 else f"{d} day" if d == 1 else f"{d} days"


def _ring(part: int, whole: int) -> str:
    """Ring drawn with CSS (st.html removes SVG) that fills with part / whole; grey with '–' without data."""
    share = part / whole if whole else 0
    text, cls = (f"{share:.0%}", "pct") if whole else ("–", "pct none")
    fill = f"conic-gradient({NAVY} 0 {share * 100:.1f}%, #E3E8EF {share * 100:.1f}% 100%)"
    return (f"<div class='dial'><div class='arc' style='background:{fill};'></div>"
            f"<div class='{cls}'>{text}</div></div>")


def kpi_rings(title: str, caption: str, rates: list[dict], figures: list[dict]) -> None:
    """KPIs under the headline cards: rates as rings on top (label, part, whole, unit),
    plain figures below a thin line (label, value, note). No boxes, to read differently."""
    def ring_note(r: dict) -> str:
        return f"{r['part']} of {r['whole']} {r['unit']}" if r["whole"] else f"no {r['unit']} yet"

    rings = "".join(
        f"<div class='qa-ring'>{_ring(r['part'], r['whole'])}<div class='t'>{html.escape(r['label'])}</div>"
        f"<div class='n'>{html.escape(ring_note(r))}</div></div>"
        for r in rates)
    figs = "".join(
        f"<div class='qa-figure'><div class='v{' none' if f['value'] in ('–', 0) else ''}'>{html.escape(str(f['value']))}</div>"
        f"<div class='t'>{html.escape(f['label'])}</div><div class='n'>{html.escape(f.get('note', ''))}</div></div>"
        for f in figures)
    st.html(f"<div class='qa-kpi-head'><span class='t'>{html.escape(title)}</span>"
            f"<span class='c'>{html.escape(caption)}</span></div>"
            f"<div class='qa-rings'>{rings}</div><div class='qa-figures'>{figs}</div>")


def duration_text(minutes: float | None) -> str:
    """'45 min', '5 h', '2 days'."""
    if minutes is None:
        return ""
    if minutes < 60:
        return f"{minutes:.0f} min"
    if minutes < 24 * 60:
        return f"{minutes / 60:.0f} h"
    return days_text(minutes / (24 * 60))


def rate(part: int, whole: int, unit: str) -> tuple[str, str]:
    """('67%', '2 of 3 reviews') or ('–', 'no reviews yet')."""
    return (f"{part / whole:.0%}", f"{part} of {whole} {unit}") if whole else ("–", f"no {unit} yet")


def facts(rows: list[tuple[str, str]]) -> None:
    """Short label / value list, e.g. the result of a completed case."""
    st.html("<div class='qa-facts'>" + "".join(
        f"<div class='k'>{html.escape(k)}</div><div class='v'>{html.escape(str(v))}</div>" for k, v in rows)
        + "</div>")


def table(rows: list[dict], styles: dict | None = None, widths: dict | None = None) -> None:
    """Read-only table drawn in HTML: navy header, text left-aligned, '–' centred in its cell.
    styles: {column: function(value) -> css}; widths: {column: css width}."""
    if not rows:
        return
    cols = list(rows[0])
    styles, widths = styles or {}, widths or {}
    head = "".join(f"<th style='width:{widths[c]}'>{html.escape(c)}</th>" if c in widths
                   else f"<th>{html.escape(c)}</th>" for c in cols)
    body = []
    for r in rows:
        tds = []
        for c in cols:
            v = r[c]
            text = EMPTY if v in (None, "") else str(v)
            css = "text-align:center;color:#9AA3AF;" if text == EMPTY else (styles[c](v) if c in styles else "")
            tds.append(f"<td style='{css}'>{html.escape(text)}</td>")
        body.append(f"<tr>{''.join(tds)}</tr>")
    st.html(f"<table class='qa-table'><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>")


def dash(value) -> str:
    """'–' for an empty cell, so tables never show blanks."""
    return EMPTY if value in (None, "") else value


def centered_dash_style(value) -> str:
    return "text-align: center;" if value == EMPTY else ""


def label(text: str, help_html: str | None = None) -> None:
    """Field label with an optional '?' right after the word; its box opens to the right."""
    tip = (f"<span class='qa-help'>?<span class='qa-tip'>{help_html}</span></span>" if help_html else "")
    st.html(f"<div class='qa-label'>{html.escape(text)}{tip}</div>")


def case_head(case_id: str, exam: str) -> None:
    st.html(f"<div class='qa-case-head'><span class='eb'>Selected case:</span>"
            f"<span class='case'>{html.escape(case_id)} - {html.escape(exam)}</span></div>")


def assigned_to(name: str | None) -> None:
    """'ASSIGNED TO: Dr. X' on one line; 'Unassigned' (grey) while the case has no reviewer."""
    value = (f"<span class='v'>{html.escape(name)}</span>" if name
             else "<span class='v none'>Unassigned</span>")
    st.html(f"<div class='qa-reported'><span class='l'>Assigned to:</span>{value}</div>")


def status_line(status: str, sentence: str) -> None:
    """Status badge in its colour, followed by what the status means for this case."""
    bg, fg = STATUS_STYLE[status]
    st.html(f"<div class='qa-status-line'><span class='badge' style='background:{bg};color:{fg};'>"
            f"{html.escape(status_label(status))}</span><span>{html.escape(sentence)}</span></div>")


def bold_text(text: str) -> str:
    """Bold look inside plain-text widgets (select options): Unicode sans-serif bold letters.
    Accents are kept as combining marks."""
    import unicodedata
    out = []
    for ch in unicodedata.normalize("NFD", text):
        if "A" <= ch <= "Z":
            out.append(chr(0x1D5D4 + ord(ch) - 65))
        elif "a" <= ch <= "z":
            out.append(chr(0x1D5EE + ord(ch) - 97))
        else:
            out.append(ch)
    return "".join(out)


def table_hint(main: str, sub: str) -> None:
    """Instruction above a table (more visible), with a smaller line under it."""
    st.html(f"<div class='qa-hint'>{html.escape(main)}</div><div class='qa-hint-sub'>{html.escape(sub)}</div>")


def section_rule(title: str, caption: str | None = None, help_html: str | None = None) -> None:
    """Large section title with an optional '?' (box on hover) and a short line under it."""
    tip = f"<span class='qa-help'>?<span class='qa-tip'>{help_html}</span></span>" if help_html else ""
    st.html(f"<div class='qa-rule'>{html.escape(title)}{tip}</div>"
            + (f"<div class='qa-rule-caption'>{html.escape(caption)}</div>" if caption else ""))


def section_divider() -> None:
    """Thin line between two sections."""
    st.html("<hr class='qa-rule-divider'>")


def type_cards(cards: list[dict]) -> None:
    """One card per finding type, 3 per row, with the same thin navy line on top of every card
    (the type colours are used in the tables only).
    Each card: key, name, open, resolved, pills [(text, 'urgent'|'oldest')]
    and note (grey text when there are no pills)."""
    out = []
    for c in cards:
        o_cls = "" if c["open"] else "z"
        r_cls = "g" if c["resolved"] else "z"
        pill_list = c.get("pills", [])
        pills = "".join(f"<span class='qa-pill {kind}'>{html.escape(text)}</span>" for text, kind in pill_list)
        if len(pill_list) == 2:          # centred on the gap between the two pills
            pills = f"<div class='qa-pills'>{pills}</div>"
        out.append(
            f"<div class='qa-type'><div class='nm'>"
            f"{html.escape(c['name'])}</div><div class='body'><div class='pair'>"
            f"<div><b class='{o_cls}'>{c['open']}</b><span>Open</span></div>"
            f"<div><b class='{r_cls}'>{c['resolved']}</b><span>Resolved</span></div></div>"
            f"<div class='note'>{pills or html.escape(c.get('note', ''))}</div></div></div>")
    st.html(f"<div class='qa-types'>{''.join(out)}</div>")


def type_help(definitions: dict[str, tuple[str, str]]) -> str:
    """Hover text for the finding types: each name in bold, then its definition.
    definitions: {key: (name, one-sentence definition)}."""
    rows = []
    for key, (name, text) in definitions.items():
        rows.append(f"<div class='row'><b>{html.escape(name)}:</b> {html.escape(text)}</div>")
    return "".join(rows)


def type_cell_style(key: str) -> str:
    """'Finding type' table cell: light background, bold text in the type's colour (like status cells)."""
    bg, fg = TYPE_COLORS.get(key, ("#EEF1F5", "#4A5568"))
    return f"background:{bg}; color:{fg}; font-weight:600;"


def showing(text: str) -> None:
    """Small 'Showing x of y' line above a table."""
    st.html(f"<div class='qa-showing'>{html.escape(text)}</div>")


def unit(text: str) -> None:
    """Small unit next to a number field, e.g. 'days'."""
    st.html(f"<div class='qa-unit'>{html.escape(text)}</div>")
