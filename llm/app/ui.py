"""Shared look of the demo app: top bar, status colours, KPI cards and section titles.
Presentation only: nothing here reads or changes the cases."""
import html

import streamlit as st

NAVY = "#1F3A5F"
MUTED = "#6B7280"
ACCENT = "#1E6FD9"        # clinical blue for active and highlighted elements
DEMO_TAG = "Demo"          # set by main.py from the data mode of the cases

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
    "report_discrepancy": ("#EFE7F7", "#7445B0"),
    "pending_images": ("#E0F4F2", "#2A9D96"),
    "clinical_history_missing": ("#FCF5D9", "#8A6D0B"),
    "follow_up": ("#FCEFE1", "#A65A1A"),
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
    st.html(SKIN)
    st.html(SKIN_TOP)
    st.html(SKIN_CHART)
    st.html(SKIN_PIPE)
    st.html(SKIN_QUIET)
    st.html(SKIN_PANELS)


APP_NAME = "Report Review Assistant"
APP_TAGLINE = "Second-look review of radiology reports at risk of an addendum"


def top_bar(role: str, detail: str | None = None, demo: bool = True, who: str | None = None,
            tiles: list[tuple[str, object, str]] | None = None, below: str | None = None) -> None:
    """Breadcrumb with today's date and the demo tag, then a greeting card for the role
    with a few numbers (tiles: icon, value, label). below: optional card shown under the greeting."""
    from datetime import date, datetime
    title = PAGE_TITLES.get(role, role)
    hour = datetime.now().hour
    hello = "Good morning," if hour < 12 else "Good afternoon," if hour < 19 else "Good evening,"
    tag = f"<span class='qa-chip demo'>{html.escape(DEMO_TAG)}</span>" if demo else ""
    today = date.today().strftime("%a, %d %b %Y")
    line = HERO_LINES.get(role, APP_TAGLINE).format(detail=detail or "")
    tile_html = "".join(
        f"<div class='tile'><span class='ti i-{icon}'></span><div><b>{html.escape(str(value))}</b>"
        f"<span>{html.escape(text)}</span></div></div>" for icon, value, text in (tiles or []))
    crumb = (f"<div class='qa-crumb'><div class='l'><span class='home'></span><span>Radiology QA</span>"
            f"<span class='sep'>›</span><span class='cur'>{html.escape(title)}</span></div>"
            f"<div class='r'><span class='qa-chip date'>{today}</span>{tag}</div></div>")
    hero = (f"<div class='qa-hero'><div class='txt'><div class='hi'>{hello}</div>"
            f"<div class='nm'>{html.escape(who or role)}</div><div class='ln'>{html.escape(line)}</div>"
            + (f"<div class='tiles'>{tile_html}</div>" if tile_html else "") + "</div></div>")
    st.html(crumb + hero + (below or ""))
    # confirmation of the last action, kept across the rerun (a toast followed by st.rerun() is lost)
    if msg := st.session_state.pop("flash", None):
        st.success(msg)


HERO_LINES = {"QA manager": "Here is where the second-look review stands today",
              "Reviewer": "Your cases for a blind second look",
              "Finding owner": "Findings forwarded to {detail}"}


PAGE_TITLES = {"QA manager": "Review program", "Reviewer": "My reviews", "Finding owner": "Findings to act on"}


def app_bar(name: str, detail: str, badge: str) -> None:
    """Blue bar across the top: product name on the left, the signed-in user on the right."""
    st.html(f"<div class='qa-appbar'><div class='brand'><span class='mark'></span><span class='n'>{APP_NAME}</span>"
            f"<span class='d'>Radiology · Quality and safety</span></div>"
            f"<div class='me'><div class='t'><b>{html.escape(name)}</b><span>{html.escape(detail)}</span></div>"
            f"<span class='av'>{html.escape(badge)}</span></div></div>")


def profile_html(name: str, detail: str, badge: str) -> str:
    """User card at the top of the side bar."""
    return (f"<div class='qa-profile'><span class='av'>{html.escape(badge)}</span>"
            f"<div class='nm'>{html.escape(name)}</div><div class='rl'>{html.escape(detail)}</div></div>")


def title(text: str) -> None:
    """Larger section title, for the main blocks of a screen."""
    st.html(f"<div class='qa-title'>{html.escape(text)}</div>")


def section(title: str, caption: str | None = None) -> None:
    """Section title with an optional one-line explanation (same size everywhere)."""
    st.html(f"<div class='qa-section'>{html.escape(title)}</div>"
            + (f"<div class='qa-section-caption'>{html.escape(caption)}</div>" if caption else ""))


KPI_ICONS = {"In queue": "inbox", "In review": "search", "Open findings": "flag", "Completed reviews": "check",
             "Cases resolved": "shield", "Review share and expected yield": "pie", "Completion rate": "check",
             "Findings that led to an addendum": "file", "Findings rate, queue vs random share": "bars",
             "Open announcements and pending prior studies": "bell", "Data completeness": "db"}


def kpi_cards(cards: list[dict], columns: int | None = None) -> None:
    """Row of KPI cards. Each card: label, value, optional sub (text under the value),
    alert (sub in red) and zero (value greyed out). Labels wrap instead of being cut.
    A small icon sits top right (by label; bar chart when the label has none)."""
    cols = columns or len(cards)
    items = []
    for c in cards:
        cls = "qa-kpi zero" if c.get("zero") else "qa-kpi"
        sub = ""
        if c.get("sub"):
            sub = f"<div class='sub{' alert' if c.get('alert') else ''}'>{html.escape(str(c['sub']))}</div>"
        flag = f"<div class='sub alert'>{html.escape(str(c['flag']))}</div>" if c.get("flag") else ""
        icon = KPI_ICONS.get(c["label"], "bars")
        items.append(f"<div class='{cls}'><div class='top'><div class='label'>{html.escape(c['label'])}</div>"
                     f"<span class='qa-ico i-{icon}'></span></div>"
                     f"<div class='value'>{html.escape(str(c['value']))}</div>{sub}{flag}</div>")
    st.html(f"<div class='qa-kpis' style='grid-template-columns:repeat({cols}, minmax(0, 1fr));'>"
            + "".join(items) + "</div>")


def _ring_html(share: float | None, text: str) -> str:
    """Ring filled to the share (CSS, since st.html removes SVG); grey and empty without a share."""
    deg = 0 if share is None else max(0.0, min(1.0, share)) * 100
    return (f"<div class='ring{' off' if share is None else ''}' style='--p:{deg:.1f}'>"
            f"<span>{html.escape(text)}</span></div>")


def indicator_section(title: str, question: str, icon: str, items: list[dict]) -> None:
    """One group of quality indicators: a heading with the question it answers, then one tile per indicator.
    Each tile has a visual (kind: ring, compare, count or segments), a plain sentence (headline) and a
    small detail line. Shares that rest on too few cases are drawn grey and empty, never as a number."""
    tiles = []
    for c in items:
        kind = c["kind"]
        if kind == "ring":
            vis = _ring_html(c.get("share"), c.get("value", "–"))
        elif kind == "compare":
            rows = "".join(
                f"<div class='cmp'><span class='n'>{html.escape(name)}</span><div class='tr'>"
                + (f"<i style='width:{sh * 100:.0f}%'></i>" if sh is not None else "")
                + f"</div><span class='p{' off' if sh is None else ''}'>{'–' if sh is None else f'{sh:.0%}'}</span></div>"
                for name, sh in c["bars"])
            vis = f"<div class='cmps'>{rows}</div>"
        elif kind == "count":
            unit = f"<small>{html.escape(c['unit'])}</small>" if c.get("unit") else ""
            vis = f"<div class='cnt'><div><b>{html.escape(str(c['value']))}</b>{unit}</div></div>"
        else:  # segments
            segs = "".join(f"<i class='{'on' if k < c['filled'] else ''}'></i>" for k in range(c["total"]))
            vis = (f"<div class='segs'><div class='row'>{segs}</div>"
                   f"<b class='{'off' if c['value'] == '–' else ''}'>{html.escape(str(c['value']))}</b></div>")
        flag = f"<div class='fl'>{html.escape(str(c['flag']))}</div>" if c.get("flag") else ""
        detail = f"<div class='d'>{html.escape(c['detail'])}</div>" if c.get("detail") else ""
        tiles.append(f"<div class='tile'><div class='lb'>{html.escape(c['label'])}</div><div class='vis'>{vis}</div>"
                     f"<div class='hl'>{html.escape(c['headline'])}</div>{detail}{flag}</div>")
    st.html(f"<div class='qa-indsec'><div class='sh'><span class='qa-ico i-{icon}'></span><div>"
            f"<b>{html.escape(title)}</b><span>{html.escape(question)}</span></div></div>"
            f"<div class='tiles'>{''.join(tiles)}</div></div>")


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


# --- Skin: soft grey-blue canvas, white cards, side bar navigation, clinical blue accent ---------
# Icons are simple line drawings written here (no images from outside), used as CSS backgrounds
# because st.html removes inline SVG.

_ICON_PATHS = {
    "inbox": "<path d='M22 12h-6l-2 3h-4l-2-3H2'/><path d='M5.5 5.1 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.5-6.9A2 2 0 0 0 16.8 4H7.2a2 2 0 0 0-1.7 1.1z'/>",
    "search": "<circle cx='11' cy='11' r='7'/><path d='m21 21-4.3-4.3'/>",
    "flag": "<path d='M4 22V4'/><path d='M4 4h12l-2 4 2 4H4'/>",
    "check": "<circle cx='12' cy='12' r='9'/><path d='m8 12 3 3 5-6'/>",
    "shield": "<path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/><path d='m9 12 2 2 4-4'/>",
    "pie": "<path d='M21 12A9 9 0 1 1 12 3v9z'/><path d='M15 3.5A9 9 0 0 1 20.5 9H15z'/>",
    "file": "<path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/><path d='M14 2v6h6'/><path d='M8 13h8M8 17h5'/>",
    "bars": "<path d='M4 20V10M10 20V4M16 20v-7M22 20H2'/>",
    "bell": "<path d='M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9'/><path d='M13.7 21a2 2 0 0 1-3.4 0'/>",
    "db": "<ellipse cx='12' cy='5' rx='8' ry='3'/><path d='M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5'/><path d='M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3'/>",
    "grid": "<rect x='3' y='3' width='7' height='7' rx='1.5'/><rect x='14' y='3' width='7' height='7' rx='1.5'/><rect x='3' y='14' width='7' height='7' rx='1.5'/><rect x='14' y='14' width='7' height='7' rx='1.5'/>",
    "clipboard": "<rect x='5' y='4' width='14' height='18' rx='2'/><path d='M9 4V2h6v2'/><path d='m9 13 2 2 4-4'/>",
    "plus": "<path d='M12 5v14M5 12h14'/>",
    "report": "<path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/><path d='M14 2v6h6'/><path d='m8.5 14.5 2.5 2.5 4.5-5'/>",
}


def _icon(name: str, colour: str, width: float = 2) -> str:
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
           f"stroke='{colour}' stroke-width='{width}' stroke-linecap='round' stroke-linejoin='round'>"
           f"{_ICON_PATHS[name]}</svg>")
    # fully percent-encoded: st.html drops a <style> block that contains a raw '<svg'
    from urllib.parse import quote
    return 'url("data:image/svg+xml;utf8,' + quote(svg, safe=" =:/.,-") + '")'


_ICON_CSS = "".join(f".qa-ico.i-{n} {{background-image:{_icon(n, ACCENT)};}}\n" for n in _ICON_PATHS)
_NAV = ["grid", "clipboard", "flag"]          # QA manager, Reviewer, Finding owner
_NAV_CSS = "".join(
    f"[data-testid='stSidebar'] [role='radiogroup'] > div:nth-child({i}) [data-testid='stRadioOption'] [data-testid='stMarkdownContainer']"
    f"{{background-image:{_icon(n, '#667085', 1.8)};}}\n"
    f"[data-testid='stSidebar'] [role='radiogroup'] > div:nth-child({i})[data-selected='true'] [data-testid='stRadioOption'] [data-testid='stMarkdownContainer']"
    f"{{background-image:{_icon(n, '#FFFFFF', 1.8)};}}\n"
    for i, n in enumerate(_NAV, 1))

SKIN = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {--qa-bg:#F4F6FA; --qa-card:#FFFFFF; --qa-line:#E8ECF2; --qa-text:#101828; --qa-muted:#667085;
  --qa-accent:%(accent)s; --qa-accent-soft:#EAF2FD; --qa-shadow:0 1px 2px rgba(16,24,40,0.04), 0 1px 3px rgba(16,24,40,0.06);}
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp textarea, .stApp li, .stApp table
  {font-family:'Inter', 'Source Sans Pro', system-ui, sans-serif;}
.stApp {background:var(--qa-bg);}
header[data-testid="stHeader"] {background:transparent;}
.block-container {padding-top:2.2rem; max-width:1500px;}

/* side bar */
[data-testid="stSidebar"] {background:#fff; border-right:1px solid var(--qa-line);}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:0.6rem;}
.qa-brand {display:flex; align-items:center; gap:0.7rem; padding:0.2rem 0 1.1rem 0; border-bottom:1px solid var(--qa-line);}
.qa-brand .mark {width:38px; height:38px; border-radius:11px; flex:none;
  background:%(plus)s center/22px no-repeat, linear-gradient(135deg, #3B8CF0, #1559B8);
  box-shadow:0 2px 6px rgba(30,111,217,0.35);}
.qa-brand .n {font-size:1.12rem; font-weight:700; color:var(--qa-text); line-height:1.15;}
.qa-brand .d {font-size:0.74rem; color:var(--qa-muted); margin-top:2px;}
.qa-side-label {font-size:0.7rem; font-weight:600; letter-spacing:0.09em; text-transform:uppercase; color:#98A2B3;
  margin:1.1rem 0 0.2rem 0.2rem;}
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stRadio"] > div,
[data-testid="stSidebar"] [role="radiogroup"] {gap:4px; width:100%% !important;}
[data-testid="stExpander"] details {background:#fff; border-color:var(--qa-line); border-radius:12px;}
[data-testid="stSidebar"] [role="radiogroup"] > div {width:100%%; padding:0.55rem 0.75rem; border-radius:10px;
  transition:background 0.12s;}
[data-testid="stSidebar"] [role="radiogroup"] > div:hover {background:#F2F5F9;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {width:100%%; cursor:pointer;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {display:none;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"]
  {padding-left:1.75rem; background-repeat:no-repeat; background-position:left center; background-size:18px;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {font-size:0.93rem; font-weight:600; color:#344054;}
[data-testid="stSidebar"] [data-testid="stRadioCaption"] {padding-left:1.75rem; margin-left:0;}
[data-testid="stSidebar"] [data-testid="stRadioCaption"] p {font-size:0.75rem; color:var(--qa-muted);}
[data-testid="stSidebar"] [role="radiogroup"] > div[data-selected="true"] {background:var(--qa-accent);
  box-shadow:0 2px 6px rgba(30,111,217,0.3);}
[data-testid="stSidebar"] [role="radiogroup"] > div[data-selected="true"] p {color:#fff !important;}
[data-testid="stSidebar"] [role="radiogroup"] > div[data-selected="true"] [data-testid="stRadioCaption"] p {color:rgba(255,255,255,0.82) !important;}
[data-testid="stSidebarHeader"] {height:2.2rem; min-height:0; padding-top:0.6rem;}
[data-testid="stAppDeployButton"] {display:none;}
.qa-user {display:flex; align-items:center; gap:0.7rem; border-top:1px solid var(--qa-line); padding-top:1rem; margin-top:0.6rem;}
.qa-user .av {width:40px; height:40px; border-radius:50%%; background:var(--qa-accent-soft); color:var(--qa-accent);
  font-weight:700; font-size:0.85rem; display:flex; align-items:center; justify-content:center; flex:none;}
.qa-user .nm {font-size:0.92rem; font-weight:600; color:var(--qa-text); line-height:1.2;}
.qa-user .rl {font-size:0.78rem; color:var(--qa-muted);}

/* page header */
.qa-page {display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; margin:0 0 1.3rem 0;}
.qa-page .h {font-size:1.6rem; font-weight:700; color:var(--qa-text); letter-spacing:-0.01em; line-height:1.2;}
.qa-page .s {font-size:0.95rem; color:var(--qa-muted); margin-top:0.3rem;}
.qa-page .r {display:flex; gap:0.5rem; flex-wrap:wrap; justify-content:flex-end;}
.qa-chip {font-size:0.8rem; font-weight:500; padding:0.4rem 0.8rem; border-radius:10px; white-space:nowrap;
  background:#fff; border:1px solid var(--qa-line); color:#344054;}
.qa-chip.demo {background:#FFF6E5; border-color:#F6DFAE; color:#8A5A00;}

/* cards */
.qa-kpis {gap:1rem;}
.qa-kpi {background:var(--qa-card); border:1px solid var(--qa-line); border-radius:14px; padding:1.05rem 1.15rem;
  box-shadow:var(--qa-shadow);}
.qa-kpi .top {display:flex; justify-content:space-between; align-items:flex-start; gap:0.6rem;}
.qa-kpi .label {color:#475467; font-size:0.9rem; font-weight:500;}
.qa-kpi .value {color:var(--qa-text); font-size:2rem; font-weight:600; margin-top:0.35rem; letter-spacing:-0.01em;}
.qa-kpi .sub {color:var(--qa-muted); font-size:0.82rem; margin-top:0.35rem;}
.qa-kpi.zero .value {color:#C0C7D2;}
.qa-ico {width:42px; height:42px; border-radius:10px; flex:none; background-color:var(--qa-accent-soft);
  background-repeat:no-repeat; background-position:center; background-size:21px;}
%(icons)s
%(nav)s
[data-testid="stVerticalBlockBorderWrapper"], .st-key-selected_case {background:#fff !important;
  border-color:var(--qa-line) !important; border-radius:14px !important; box-shadow:var(--qa-shadow);}
.qa-rings, .qa-figures {background:#fff; border:1px solid var(--qa-line); border-radius:14px; box-shadow:var(--qa-shadow);}
.qa-rings {padding:1.3rem 1rem 1.1rem 1rem; margin-bottom:1rem;}
.qa-ring .dial .pct, .qa-figure .v {color:var(--qa-text);}
.qa-figure {border-left-color:var(--qa-line);}
.qa-type {border:1px solid var(--qa-line); border-radius:14px; box-shadow:var(--qa-shadow); border-top:1px solid var(--qa-line);}
.qa-type .pair b {color:var(--qa-text);}
.qa-title, .qa-rule, .qa-kpi-head .t {color:var(--qa-text);}
.qa-case-head {background:#F8FAFC; color:var(--qa-text); border-radius:13px 13px 0 0; border-bottom-color:var(--qa-line);}
.qa-case-head .eb {color:var(--qa-text);}

/* tables */
.qa-table {border:1px solid var(--qa-line); border-radius:12px; box-shadow:var(--qa-shadow);}
.qa-table th {background:#fff; color:#344054; border-bottom:1px solid var(--qa-line);}
.qa-table th + th, .qa-table td + td {border-left:none;}
.qa-table td {border-top:1px solid #F0F2F5; padding:0.65rem 0.8rem;}

/* tabs: white bar, active tab in soft blue */
[data-testid="stTabs"] [role="tablist"] {gap:4px; border:1px solid var(--qa-line); border-radius:12px; padding:5px;
  background:#fff; box-shadow:var(--qa-shadow);}
[data-testid="stTab"] {border-radius:9px; padding:0.6rem 0; background:transparent;}
[data-testid="stTab"] + [data-testid="stTab"] {border-left:none;}
[data-testid="stTab"] p {font-size:0.98rem; font-weight:600; color:#475467;}
[data-testid="stTab"]:hover {background:#F2F5F9;}
[data-testid="stTab"][aria-selected="true"] {background:var(--qa-accent-soft);}
[data-testid="stTab"][aria-selected="true"] p {color:var(--qa-accent);}

/* buttons and inputs */
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] {background:var(--qa-accent);
  border-color:var(--qa-accent); border-radius:10px;}
.stButton button, .stFormSubmitButton button {border-radius:10px;}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-testid="stNumberInputContainer"] {border-radius:10px !important;}
</style>""" % {"accent": ACCENT, "plus": _icon("plus", "#FFFFFF", 2.6), "icons": _ICON_CSS, "nav": _NAV_CSS}


_HERO_ART = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 260 200' fill='none' stroke='#FFFFFF' stroke-linecap='round'>"
             "<circle cx='150' cy='100' r='86' stroke-opacity='0.18' stroke-width='2'/>"
             "<circle cx='150' cy='100' r='62' stroke-opacity='0.28' stroke-width='2'/>"
             "<circle cx='150' cy='100' r='38' stroke-opacity='0.4' stroke-width='2'/>"
             "<path d='M150 4v28M150 168v28M54 100h28M218 100h28' stroke-opacity='0.35' stroke-width='2'/>"
             "<path d='M156 72h-20a5 5 0 0 0-5 5v46a5 5 0 0 0 5 5h28a5 5 0 0 0 5-5V85z' fill='#FFFFFF' fill-opacity='0.16' stroke-opacity='0.75' stroke-width='2.5' stroke-linejoin='round'/>"
             "<path d='M156 72v13h13' stroke-opacity='0.75' stroke-width='2.5' stroke-linejoin='round'/>"
             "<path d='m141 104 6 6 11-12' stroke-width='3.5' stroke-linejoin='round'/>"
             "<path d='M14 150h40l10-22 14 44 12-30 8 8h40' stroke-opacity='0.55' stroke-width='2.5' stroke-linejoin='round'/>"
             "<path d='M30 40h6M33 37v6M232 168h6M235 165v6M236 30h6M239 27v6' stroke-opacity='0.5' stroke-width='2'/></svg>")


def _url(svg: str) -> str:
    from urllib.parse import quote
    return 'url("data:image/svg+xml;utf8,' + quote(svg, safe=" =:/.,-") + '")'


_HERO_ICON_CSS = "".join(f".qa-hero .ti.i-{n} {{background-image:{_icon(n, '#FFFFFF', 2)};}}\n" for n in _ICON_PATHS)
_HOME = _icon("grid", ACCENT, 2)

SKIN_TOP = ("""<style>
/* blue bar across the top; the side bar and the page start under it */
.qa-appbar {position:fixed; top:0; left:0; right:0; height:58px; z-index:999989; display:flex; align-items:center;
  justify-content:space-between; padding:0 1.4rem 0 1.2rem;
  background:linear-gradient(90deg, #1B5FC4, #1E6FD9 55%, #2F80ED); box-shadow:0 2px 10px rgba(16,24,40,0.12);}
.qa-appbar .brand {display:flex; align-items:center; gap:0.65rem;}
.qa-appbar .mark {width:34px; height:34px; border-radius:10px; background:PLUS center/20px no-repeat, rgba(255,255,255,0.18);
  border:1px solid rgba(255,255,255,0.35);}
.qa-appbar .n {font-size:1.1rem; font-weight:700; color:#fff; letter-spacing:-0.01em;}
.qa-appbar .d {font-size:0.78rem; color:rgba(255,255,255,0.78); padding-left:0.7rem; margin-left:0.2rem;
  border-left:1px solid rgba(255,255,255,0.3);}
.qa-appbar .me {display:flex; align-items:center; gap:0.65rem; margin-right:3.2rem;}
.qa-appbar .me .t {text-align:right; line-height:1.2;}
.qa-appbar .me b {display:block; color:#fff; font-size:0.88rem; font-weight:600;}
.qa-appbar .me .t span {color:rgba(255,255,255,0.75); font-size:0.74rem;}
[data-testid='stSidebar'] [data-testid='stElementContainer']:has([data-testid='stRadio']),
[data-testid='stSidebar'] [data-testid='stRadio'] label[data-testid='stRadioOption'] {width:100% !important;}
[data-testid='stSidebar'] [role='radiogroup'] > div {box-sizing:border-box;}
.qa-appbar .av {width:36px; height:36px; border-radius:50%; background:#fff; color:#1E6FD9; font-weight:700;
  font-size:0.8rem; display:flex; align-items:center; justify-content:center; box-shadow:0 0 0 2px rgba(255,255,255,0.4);}
header[data-testid="stHeader"] {background:transparent; height:58px; z-index:999990;}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] svg {color:#fff !important; fill:#fff;}
[data-testid="stSidebar"] {top:58px !important; height:calc(100vh - 58px) !important;}
.block-container {padding-top:4.9rem !important;}

/* side bar profile */
.qa-profile {display:flex; flex-direction:column; align-items:center; text-align:center; padding:0.4rem 0 1.1rem 0;
  border-bottom:1px solid var(--qa-line);}
.qa-profile .av {width:64px; height:64px; border-radius:50%; background:linear-gradient(135deg, #EAF2FD, #D6E6FB);
  color:#1E6FD9; font-weight:700; font-size:1.2rem; display:flex; align-items:center; justify-content:center;
  box-shadow:0 0 0 4px #fff, 0 0 0 5px #D6E6FB;}
.qa-profile .nm {font-size:1rem; font-weight:700; color:var(--qa-text); margin-top:0.7rem;}
.qa-profile .rl {font-size:0.8rem; color:var(--qa-muted); margin-top:2px;}

/* breadcrumb */
.qa-crumb {display:flex; justify-content:space-between; align-items:center; margin:0 0 1rem 0;}
.qa-crumb .l {display:flex; align-items:center; gap:0.55rem; font-size:0.9rem; color:#475467;}
.qa-crumb .home {width:18px; height:18px; background:HOME center/18px no-repeat;}
.qa-crumb .sep {color:#98A2B3;}
.qa-crumb .cur {color:var(--qa-accent); font-weight:600;}
.qa-crumb .r {display:flex; gap:0.5rem;}

/* greeting card */
.qa-hero {position:relative; overflow:hidden; display:flex; justify-content:space-between; align-items:stretch;
  border-radius:16px; padding:1.5rem 1.8rem; margin-bottom:1.3rem; color:#fff; min-height:190px;
  background:radial-gradient(circle at 85% 120%, rgba(255,255,255,0.16) 0 30%, transparent 31%),
             radial-gradient(circle at 105% -10%, rgba(255,255,255,0.12) 0 22%, transparent 23%),
             linear-gradient(120deg, #2F80ED 0%, #1E6FD9 50%, #1857B5 100%);
  box-shadow:0 8px 24px rgba(30,111,217,0.25);}
.qa-hero .hi {font-size:0.9rem; color:rgba(255,255,255,0.85);}
.qa-hero .nm {font-size:1.8rem; font-weight:700; letter-spacing:-0.01em; margin-top:0.15rem;}
.qa-hero .ln {font-size:0.98rem; color:rgba(255,255,255,0.9); margin-top:0.25rem;}
.qa-hero .tiles {display:flex; gap:0.9rem; margin-top:1.2rem; flex-wrap:wrap;}
.qa-hero .tile {display:flex; align-items:center; gap:0.7rem; background:rgba(255,255,255,0.14);
  border:1px solid rgba(255,255,255,0.25); border-radius:12px; padding:0.6rem 1rem 0.6rem 0.6rem; min-width:190px;}
.qa-hero .ti {width:42px; height:42px; border-radius:10px; background-color:rgba(255,255,255,0.2);
  background-repeat:no-repeat; background-position:center; background-size:21px; flex:none;}
.qa-hero .tile b {display:block; font-size:1.45rem; font-weight:700; line-height:1.1;}
.qa-hero .tile span {font-size:0.8rem; color:rgba(255,255,255,0.88);}
.qa-hero .art {width:300px; flex:none; background:ART right center/contain no-repeat; margin:-0.5rem -0.6rem -0.5rem 0;}
@media (max-width: 1100px) {.qa-hero .art {display:none;}}
HEROICONS
</style>""".replace("PLUS", _icon("report", "#FFFFFF", 2)).replace("HOME", _HOME)
           .replace("ART", _url(_HERO_ART)).replace("HEROICONS", _HERO_ICON_CSS))


def pipeline(title: str, stages: list[dict], note: str | None = None, alert: str | None = None) -> None:
    """Where the cases are, as one bar split by stage instead of a row of number boxes.
    stages: label, value, sub (short line under the label), cls (colour: wait, rev, owner, done).
    note: grey text next to the title; alert: red pill at the right (e.g. urgent findings)."""
    total = sum(s["value"] for s in stages)
    segs = "".join(f"<i class='{s['cls']}' style='flex:{s['value']}'></i>" for s in stages if s["value"])
    legend = "".join(
        f"<div class='stg{' zero' if not s['value'] else ''}'><span class='dot {s['cls']}'></span>"
        f"<div><b>{html.escape(str(s['value']))}</b><span class='l'>{html.escape(s['label'])}</span>"
        f"<span class='s'>{html.escape(s.get('sub', ''))}</span></div></div>" for s in stages)
    head = (f"<div class='hd'><div><b>{html.escape(title)}</b>"
            + (f"<span>{html.escape(note)}</span>" if note else "") + "</div>"
            + (f"<span class='alert'>{html.escape(alert)}</span>" if alert else "") + "</div>")
    st.html(f"<div class='qa-pipe'>{head}<div class='bar'>{segs if total else ''}</div>"
            f"<div class='lg' style='grid-template-columns:repeat({len(stages)}, 1fr)'>{legend}</div></div>")


SKIN_CHART = """<style>
.qa-hero {min-height:0; padding:1.05rem 1.6rem; margin-bottom:1rem;}
.qa-hero .nm {font-size:1.45rem;}
.qa-hero .ln {margin-top:0.1rem;}
.qa-hero .art {display:none;}
.qa-activity {background:#fff; border:1px solid var(--qa-line); border-radius:14px; box-shadow:var(--qa-shadow);
  padding:0.85rem 1.15rem 0.6rem 1.15rem; margin-bottom:1.3rem;}
.qa-activity .hd {display:flex; justify-content:space-between; align-items:center;}
.qa-activity .hd b {font-size:0.98rem; color:var(--qa-text);}
.qa-activity .hd div > span {font-size:0.78rem; color:var(--qa-muted); margin-left:0.5rem;}
.qa-activity .sum {display:flex; gap:1.2rem; font-size:0.8rem; color:#475467;}
.qa-activity .sum b {color:var(--qa-text);}
.qa-activity .sum i {display:inline-block; width:14px; height:3px; border-radius:2px; margin-right:6px; vertical-align:3px;}
.qa-activity i.la {background:repeating-linear-gradient(90deg, #F59E0B 0 5px, transparent 5px 8px);}
.qa-activity i.lc {background:var(--qa-accent);}
.qa-activity .chart {width:100%; height:130px; background-size:100% 100%; background-repeat:no-repeat; margin-top:0.5rem;}
.qa-activity .x {display:grid; border-top:1px solid var(--qa-line); padding-top:5px; text-align:center;}
.qa-activity .x span {display:block; font-size:0.72rem; color:#667085;}
.qa-activity .x em {font-style:normal; font-size:0.72rem; color:#98A2B3;}
.qa-activity .x b.a {color:#D97706;}
.qa-activity .x b.c {color:var(--qa-accent);}
</style>"""


SKIN_PIPE = """<style>
.qa-pipe {margin:0.4rem 0 1.6rem 0;}
.qa-pipe .hd {display:flex; justify-content:space-between; align-items:baseline; margin-bottom:0.7rem;}
.qa-pipe .hd b {font-size:1.05rem; color:var(--qa-text);}
.qa-pipe .hd div > span {font-size:0.85rem; color:var(--qa-muted); margin-left:0.6rem;}
.qa-pipe .alert {font-size:0.85rem; font-weight:500; color:#912018;}
.qa-pipe .alert::before {content:'!'; font-family:Arial, sans-serif; font-weight:900; font-size:1.3em;
  line-height:1; color:#D92D20; margin-right:7px; vertical-align:-0.08em; -webkit-text-stroke:0.6px #D92D20;}
.qa-pipe .bar {display:flex; gap:3px; height:12px; border-radius:999px; overflow:hidden; background:#E9EDF3;}
.qa-pipe .bar i {height:100%;}
.qa-pipe .lg {display:grid; margin-top:0.9rem;}
.qa-pipe .stg {display:flex; gap:0.55rem; align-items:flex-start; padding-right:0.8rem;}
.qa-pipe .stg + .stg {border-left:1px solid var(--qa-line); padding-left:1rem;}
.qa-pipe .dot {width:10px; height:10px; border-radius:50%; margin-top:0.55rem; flex:none;}
.qa-pipe .stg b {display:block; font-size:1.55rem; font-weight:700; color:var(--qa-text); line-height:1.15;}
.qa-pipe .stg .l {display:block; font-size:0.88rem; font-weight:500; color:#344054;}
.qa-pipe .stg .s {display:block; font-size:0.78rem; color:var(--qa-muted); margin-top:1px;}
.qa-pipe .stg.zero b {color:#C0C7D2;}
.qa-pipe .wait {background:#F5B544;}
.qa-pipe .rev {background:var(--qa-accent);}
.qa-pipe .owner {background:#9B8AFB;}
.qa-pipe .done {background:#12B76A;}
</style>"""


# header chips as plain text: date and data source, no coloured pills
SKIN_QUIET = """<style>
.qa-crumb .r {gap:0; align-items:center;}
.qa-chip, .qa-chip.demo {background:none; border:none; padding:0; border-radius:0; color:var(--qa-muted);
  font-size:0.85rem; font-weight:400;}
.qa-chip.demo::before {content:'·'; margin:0 0.55rem; color:#98A2B3;}
</style>"""


SKIN_PANELS = """<style>
.qa-indsec {margin:0.6rem 0 1.6rem 0;}
.qa-indsec .sh {display:flex; align-items:center; gap:0.8rem; margin-bottom:0.85rem;}
.qa-indsec .sh .qa-ico {width:40px; height:40px; background-size:20px;}
.qa-indsec .sh b {display:block; font-size:1.1rem; color:var(--qa-text);}
.qa-indsec .sh span {font-size:0.88rem; color:var(--qa-muted);}
.qa-indsec .tiles {display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:1rem;}
.qa-indsec .tile {background:#fff; border:1px solid var(--qa-line); border-radius:14px; box-shadow:var(--qa-shadow);
  padding:1.1rem 1.2rem 1.15rem 1.2rem; display:flex; flex-direction:column;}
.qa-indsec .lb {font-size:0.78rem; font-weight:600; letter-spacing:0.05em; text-transform:uppercase; color:#667085;}
.qa-indsec .vis {height:112px; display:flex; align-items:center; margin:0.7rem 0 0.6rem 0;}
.qa-indsec .hl {font-size:0.97rem; font-weight:600; color:var(--qa-text); line-height:1.4;}
.qa-indsec .d {font-size:0.82rem; color:var(--qa-muted); margin-top:0.4rem; line-height:1.45;}
.qa-indsec .fl {font-size:0.82rem; color:#B42318; font-weight:500; margin-top:0.3rem;}
/* ring */
.qa-indsec .ring {--p:0; width:104px; height:104px; border-radius:50%; position:relative;
  background:conic-gradient(var(--qa-accent) calc(var(--p) * 1%), #EAF0F8 0);}
.qa-indsec .ring::after {content:''; position:absolute; inset:11px; border-radius:50%; background:#fff;}
.qa-indsec .ring span {position:absolute; inset:0; z-index:1; display:flex; align-items:center; justify-content:center;
  font-size:1.45rem; font-weight:700; color:var(--qa-text);}
.qa-indsec .ring.off {background:#EEF1F5;}
.qa-indsec .ring.off span {color:#B6BDC8; font-weight:500;}
/* two bars */
.qa-indsec .cmps {width:100%; display:flex; flex-direction:column; gap:0.9rem;}
.qa-indsec .cmp {display:grid; grid-template-columns:6.5rem 1fr 3rem; align-items:center; gap:0.7rem;}
.qa-indsec .cmp .n {font-size:0.85rem; color:#344054;}
.qa-indsec .cmp .tr {height:12px; border-radius:999px; background:#EEF1F5; overflow:hidden;}
.qa-indsec .cmp .tr i {display:block; height:100%; border-radius:999px; background:var(--qa-accent);}
.qa-indsec .cmp:nth-child(2) .tr i {background:#98A2B3;}
.qa-indsec .cmp .p {font-size:0.95rem; font-weight:700; color:var(--qa-text); text-align:right;}
.qa-indsec .cmp .p.off {color:#B6BDC8; font-weight:500;}
/* count */
.qa-indsec .cnt {display:flex; align-items:center; gap:1rem;}
.qa-indsec .cnt .qa-ico {width:56px; height:56px; border-radius:16px; background-size:26px;}
.qa-indsec .cnt b {display:block; font-size:2.6rem; font-weight:700; color:var(--qa-text); line-height:1.05;}
.qa-indsec .cnt small {font-size:0.85rem; color:var(--qa-muted);}
/* segments */
.qa-indsec .segs {width:100%;}
.qa-indsec .segs .row {display:flex; gap:5px;}
.qa-indsec .segs i {flex:1; height:22px; border-radius:5px; background:#EEF1F5;}
.qa-indsec .segs i.on {background:var(--qa-accent);}
.qa-indsec .segs b {display:block; font-size:1.45rem; font-weight:700; color:var(--qa-text); margin-top:0.6rem;}
.qa-indsec .segs b.off {color:#B6BDC8; font-weight:500;}
@media (max-width: 1100px) {.qa-indsec .tiles {grid-template-columns:1fr;}}
</style>"""
