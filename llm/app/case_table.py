"""Tables of screen 1, drawn in HTML with Streamlit components v2 (part of Streamlit,
no extra package): the case table (rows can be selected) and the history of a case.

- Navy header; every column can be sorted. No sort icon at first: the first click on a
  column sorts ascending (▲, A→Z), the next click descending (▼). Empty values stay last.
- Case table: clicking a row selects its case; the case ID is returned to Python and kept
  by Streamlit across reruns. Status shown as a badge.
- Every value is escaped before it is put into the HTML (report data never becomes
  markup), so the tables are safe for MIMIC mode too.
Presentation only: nothing here reads or changes the cases.
"""
from __future__ import annotations

import streamlit as st

CSS = """
:host { font-family: "Inter", "Source Sans Pro", "Source Sans 3", sans-serif; }
.wrap { border: 1px solid #E8ECF2; border-radius: 12px; background: #fff; overflow: hidden;
  min-height: var(--minh, 0px); box-sizing: border-box; }
.scroll { max-height: var(--maxh, 520px); overflow-y: auto; }
table { width: 100%; border-collapse: collapse; font-size: 14px; color: #1B2433;
  font-variant-numeric: tabular-nums; }
thead th { position: sticky; top: 0; background: #fff; color: #344054; font-weight: 600;
  text-align: left; padding: 0 10px; font-size: 13.5px; white-space: nowrap; user-select: none;
  z-index: 1; cursor: pointer; border-bottom: 1px solid #E8ECF2; }
thead th:hover { background: #F2F5F9; }
thead th .arrow { margin-left: 5px; font-size: 10px; }
thead th.num, td.num { text-align: right; }
tbody tr { border-top: 1px solid #EEF1F5; height: 50px; box-sizing: border-box; }
thead tr { height: 44px; }
.selectable tbody tr { cursor: pointer; }
.selectable tbody tr:hover td { background: #F7F9FC; }
tbody tr.sel td { background: #EEF5FE; }
tbody tr.sel td:first-child { box-shadow: inset 3px 0 0 #1E6FD9; }
td { padding: 0 10px; white-space: nowrap; }
td.wrap-text { white-space: normal; }
td .ci { max-width: 148px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
td.strong { font-weight: 600; }
td.mono { font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: 12.5px;
  color: #4A5A70; }
td.muted { color: #8A95A5; }
.badge { display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px 2px 9px; border-radius: 999px;
  font-weight: 600; font-size: 12.5px; line-height: 1.5; white-space: nowrap; }
.badge .dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
td .main { font-weight: 600; color: #1B2433; }
td .under { font-size: 12px; color: #6B7787; margin-top: 2px; }
"""

JS = """
export default function(component) {
  const { data, setStateValue, parentElement } = component;
  const esc = (v) => String(v).replace(/[&<>"']/g, (ch) =>
    ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[ch]));
  let root = parentElement.querySelector('.wrap');
  if (!root) { root = document.createElement('div'); root.className = 'wrap'; parentElement.appendChild(root); }
  root.classList.toggle('selectable', !!data.selectable);
  const cols = data.columns, styles = data.status_styles || {};
  const state = root._state || (root._state = { sort: null, dir: 1 });   // no sort icon at first
  state.selected = data.selected;                                        // Python holds the selection

  const empty = (v) => v === null || v === undefined || v === '';
  function cmp(a, b) {
    const c = cols.find(c => c.key === state.sort);
    const k = c.sort_by || c.key;
    const x = a[k], y = b[k];
    if (empty(x) && empty(y)) return 0;
    if (empty(x)) return 1;                              // empty values always last
    if (empty(y)) return -1;
    const r = (typeof x === 'number' && typeof y === 'number')
      ? x - y : String(x).localeCompare(String(y), undefined, { numeric: true, sensitivity: 'base' });
    return r * state.dir;
  }
  function cell(r, c) {
    let v = r[c.key];
    if (c.badge) {
      if (empty(v)) return `<td class="muted">${esc(c.empty_label || '–')}</td>`;   // never draw "null" as a badge
      const s = styles[r[c.badge]] || ['#EEF1F5', '#4B5563'];
      return `<td><span class="badge" style="background:${esc(s[0])};color:${esc(s[1])}"><span class="dot"></span>${esc(v)}</span></td>`;
    }
    if (c.under) {                                       // two lines: the value, a small line under it
      return `<td><div class="main">${esc(v)}</div><div class="under">${esc(r[c.under] || '')}</div></td>`;
    }
    if (empty(v) && c.empty_label) return `<td class="muted">${esc(c.empty_label)}</td>`;
    if (empty(v)) v = '–';
    else if (c.fmt === '3f' && typeof v === 'number') v = v.toFixed(3);
    const cls = [c.num ? 'num' : '', c.strong ? 'strong' : '', c.mono ? 'mono' : '', c.wrap ? 'wrap-text' : '',
                 c.clip ? 'clip' : ''].join(' ');
    const tip = c.clip ? ` title="${esc(v)}"` : '';                    // full text on hover
    return c.clip ? `<td class="${cls}"${tip}><div class="ci">${esc(v)}</div></td>`
                  : `<td class="${cls}">${esc(v)}</td>`;
  }
  function render() {
    const rows = state.sort ? [...data.rows].sort(cmp) : [...data.rows];
    root.style.setProperty('--maxh', data.max_height + 'px');
    root.style.setProperty('--minh', (data.min_height || 0) + 'px');
    let h = '<div class="scroll"><table><thead><tr>';
    for (const c of cols) {
      const active = state.sort === c.key;
      const arrow = active ? `<span class="arrow">${state.dir > 0 ? '▲' : '▼'}</span>` : '';
      const tip = c.help ? ` title="${esc(c.help)}"` : '';
      const width = c.width ? ` style="width:${esc(c.width)}"` : '';
      h += `<th class="${c.num ? 'num' : ''}" data-key="${esc(c.key)}"${tip}${width}>${esc(c.label)}${arrow}</th>`;
    }
    h += '</tr></thead><tbody>';
    rows.forEach((r, i) => {
      const sel = data.selectable && r[data.id_key] === state.selected;
      h += `<tr data-i="${i}" class="${sel ? 'sel' : ''}">` + cols.map(c => cell(r, c)).join('') + '</tr>';
    });
    h += '</tbody></table></div>';
    root.innerHTML = h;
    root.querySelectorAll('th').forEach(th => th.onclick = () => {
      const k = th.dataset.key;
      if (state.sort === k) state.dir = -state.dir; else { state.sort = k; state.dir = 1; }
      render();
    });
    if (data.selectable) {
      root.querySelectorAll('tbody tr').forEach(tr => tr.onclick = () => {
        const id = rows[Number(tr.dataset.i)][data.id_key];         // id from the data, not from the HTML
        state.selected = state.selected === id ? null : id;           // click the selected row again to deselect
        setStateValue('selected', state.selected);
        render();
      });
    }
  }
  render();
}
"""

_component = st.components.v2.component("qa_table", css=CSS, js=JS)


def html_table(rows: list[dict], columns: list[dict], key: str, *, selectable: bool = False,
               id_key: str | None = None, status_styles: dict | None = None,
               max_height: int = 520, min_height: int = 0) -> str | None:
    """Sortable table. columns: key, label and optional num, fmt ('3f'), strong, wrap, width,
    help, sort_by (row field used for sorting), empty_label (shown in grey when empty) and
    badge (row field with the status key; the cell is drawn as a coloured badge), clip (one line,
    cut with '…' and the full text on hover, so every row has the same height), under (row field
    shown as a small second line under the value), mono (fixed-width font, for IDs).
    min_height keeps the white table area at least that tall, even with few rows.
    With selectable=True, returns the id_key value of the selected row (or None)."""
    selected = (st.session_state.get(key) or {}).get("selected") if selectable else None
    result = _component(key=key, data={"rows": rows, "columns": columns, "selectable": selectable,
                                       "id_key": id_key, "status_styles": status_styles or {},
                                       "selected": selected, "max_height": max_height,
                                       "min_height": min_height},
                        default={"selected": None}, on_selected_change=lambda: None)
    if not selectable:
        return None
    chosen = result.selected
    return chosen if any(r[id_key] == chosen for r in rows) else None


CASE_COLUMNS = [
    {"key": "case", "label": "Case", "strong": True},
    {"key": "exam", "label": "Exam"},
    {"key": "date", "label": "Date"},
    {"key": "status", "label": "Status", "badge": "status_key", "sort_by": "status_order"},
    {"key": "reviewer", "label": "Reviewer", "empty_label": "Unassigned"},
    {"key": "score", "label": "Score", "num": True, "fmt": "3f", "help": "Model score: calibrated risk of a later addendum"},
    {"key": "rank", "label": "Rank", "num": True, "help": "Position in the ranking by model score"},
    {"key": "assigned_for", "label": "Assigned for", "sort_by": "assigned_days",
     "help": "How long an open review has been with the reviewer"},
]

HISTORY_COLUMNS = [
    {"key": "when", "label": "When", "width": "16%"},
    {"key": "what", "label": "What", "wrap": True, "width": "40%"},
    {"key": "by", "label": "By", "width": "22%"},
    {"key": "status", "label": "Status", "width": "22%"},
]


CASE_ROWS_VISIBLE = 10   # header 44 px + 10 rows of 48 px: the table never ends on half a row


def case_table(rows: list[dict], status_styles: dict, key: str,
               max_height: int = 44 + 48 * CASE_ROWS_VISIBLE) -> str | None:
    """Case table of screen 1; returns the selected case ID, or None.
    rows: case, exam, date, status (label), status_key, status_order, reviewer (None =
    unassigned), score, rank, assigned_for (text) and assigned_days (number, for sorting).
    The selection survives reruns and filter changes; if the selected case is filtered
    out, None is returned (and the row is selected again when it comes back)."""
    return html_table(rows, CASE_COLUMNS, key, selectable=True, id_key="case",
                      status_styles=status_styles, max_height=max_height)


def history_table(rows: list[dict], key: str) -> None:
    """History of one case (when, what, by, status), same look, not selectable."""
    html_table(rows, HISTORY_COLUMNS, key, max_height=360)


# --- Reviewer picker (selected-case card) -------------------------------------------------

PICKER_CSS = """
:host { font-family: "Inter", "Source Sans Pro", "Source Sans 3", sans-serif; }
.rv { display: grid; grid-template-columns: 30px 1fr 64px; column-gap: 10px; align-items: center;
  padding: 8px 10px; border: 1px solid #E3E8EF; border-radius: 8px; margin-bottom: 6px;
  font-size: 14px; color: #1B2433; cursor: pointer; background: #fff; }
.rv:last-child { margin-bottom: 0; }
.rv:hover { border-color: #B9C6D8; }
.rv.on { border-color: #1F3A5F; background: #F1F5FA; box-shadow: inset 0 0 0 1px #1F3A5F; }
.rv.cur { cursor: default; opacity: 0.6; }
.av { width: 30px; height: 30px; border-radius: 50%; background: #DCE6F3; color: #1F3A5F; font-weight: 700;
  font-size: 12px; display: flex; align-items: center; justify-content: center; }
.rv.on .av { background: #1F3A5F; color: #fff; }
.nm { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sub { font-size: 12px; color: #6B7787; margin-top: 1px; }
.tag { font-size: 11.5px; color: #8A95A5; margin-left: 6px; font-weight: 400; }
.ld { text-align: right; font-size: 12px; color: #4A5A70; font-variant-numeric: tabular-nums; }
.trk { height: 4px; border-radius: 999px; background: #E9EDF3; margin-top: 4px; overflow: hidden; }
.fill { height: 100%; background: #1F3A5F; border-radius: 999px; }
"""

PICKER_JS = """
export default function(component) {
  const { data, setStateValue, parentElement } = component;
  const esc = (v) => String(v).replace(/[&<>"']/g, (ch) =>
    ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[ch]));
  const initials = (n) => n.replace(/\\./g, ' ').split(/\\s+/)
    .filter(p => p && !['dr', 'dra', 'prof'].includes(p.toLowerCase())).slice(0, 2).map(p => p[0]).join('').toUpperCase();
  let root = parentElement.querySelector('.picker');
  if (!root) { root = document.createElement('div'); root.className = 'picker'; parentElement.appendChild(root); }
  root.style.minWidth = data.close ? '300px' : '';                     // in a dropdown: wide enough for the names
  let selected = data.selected;
  function render() {
    let h = '';
    data.options.forEach((o, i) => {
      const n = `${o.open} open review${o.open === 1 ? '' : 's'}`;
      const cls = o.current ? 'cur' : (o.name === selected ? 'on' : '');
      const pct = o.share === null ? '–' : o.share + '%';
      h += `<div class="rv ${cls}" data-i="${i}"><span class="av">${esc(initials(o.name))}</span>`
         + `<div style="min-width:0"><div class="nm">${esc(o.name)}${o.current ? '<span class="tag">current</span>' : ''}</div>`
         + `<div class="sub">${esc(n)}</div></div>`
         + `<div class="ld">${pct}<div class="trk"><div class="fill" style="width:${o.share || 0}%"></div></div></div></div>`;
    });
    root.innerHTML = h;
    root.querySelectorAll('.rv').forEach(el => el.onclick = () => {
      const o = data.options[Number(el.dataset.i)];   // name from the data, not from the HTML
      if (o.current) return;                          // the current reviewer cannot be chosen again
      selected = o.name;
      setStateValue('selected', selected);
      render();
      // inside a dropdown (popover): close it after the choice
      if (data.close) document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    });
  }
  render();
}
"""

_picker = st.components.v2.component("qa_reviewer_picker", css=PICKER_CSS, js=PICKER_JS)


def reviewer_picker(load: dict[str, int], key: str, current: str | None = None,
                    exclude: str | None = None, close: bool = False) -> str | None:
    """All reviewers in one list: click a row to choose. Each row shows the reviewer's open
    reviews and their share of all open reviews (bar), e.g. 10 open: A 5 = 50 %, B 1 = 10 %.
    Returns the chosen name (or None). The current reviewer is marked and cannot be chosen;
    exclude leaves one reviewer out of the list (the shares still count their reviews);
    close=True closes the dropdown the list sits in after a choice."""
    total = sum(load.values())
    options = [{"name": r, "open": n, "share": round(100 * n / total) if total else None,
                "current": r == current} for r, n in load.items() if r != exclude]
    selected = (st.session_state.get(key) or {}).get("selected")
    result = _picker(key=key, data={"options": options, "selected": selected, "close": close},
                     default={"selected": None}, on_selected_change=lambda: None)
    return result.selected if result.selected in load and result.selected not in (current, exclude) else None
