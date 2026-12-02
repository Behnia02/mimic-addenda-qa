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
:host { font-family: "Source Sans Pro", "Source Sans 3", sans-serif; }
.wrap { border: 1px solid #E3E8EF; border-radius: 12px; background: #fff; overflow: hidden; }
.scroll { max-height: var(--maxh, 520px); overflow-y: auto; }
table { width: 100%; border-collapse: collapse; font-size: 14px; color: #1B2433; }
thead th { position: sticky; top: 0; background: #1F3A5F; color: #fff; font-weight: 600;
  text-align: left; padding: 12px 14px; font-size: 13.5px; white-space: nowrap; user-select: none;
  z-index: 1; cursor: pointer; }
thead th:hover { background: #26466F; }
thead th .arrow { margin-left: 5px; font-size: 10px; }
thead th.num, td.num { text-align: right; }
tbody tr { border-top: 1px solid #EEF1F5; }
.selectable tbody tr { cursor: pointer; }
.selectable tbody tr:hover td { background: #F7F9FC; }
tbody tr.sel td { background: #DCE7F7; }
tbody tr.sel td:first-child { box-shadow: inset 3px 0 0 #1F3A5F; }
td { padding: 11px 14px; white-space: nowrap; }
td.wrap-text { white-space: normal; }
td.strong { font-weight: 600; }
td.muted { color: #8A93A3; font-style: italic; }
.badge { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px 3px 8px;
  border-radius: 999px; font-weight: 600; font-size: 13px; line-height: 1.4; }
.badge .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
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
      const s = styles[r[c.badge]] || ['#EEF1F5', '#4B5563'];
      return `<td><span class="badge" style="background:${esc(s[0])};color:${esc(s[1])}"><span class="dot"></span>${esc(v)}</span></td>`;
    }
    if (empty(v) && c.empty_label) return `<td class="muted">${esc(c.empty_label)}</td>`;
    if (empty(v)) v = '–';
    else if (c.fmt === '3f' && typeof v === 'number') v = v.toFixed(3);
    const cls = [c.num ? 'num' : '', c.strong ? 'strong' : '', c.wrap ? 'wrap-text' : ''].join(' ');
    return `<td class="${cls}">${esc(v)}</td>`;
  }
  function render() {
    const rows = state.sort ? [...data.rows].sort(cmp) : [...data.rows];
    root.style.setProperty('--maxh', data.max_height + 'px');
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
        state.selected = rows[Number(tr.dataset.i)][data.id_key];   // id from the data, not from the HTML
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
               max_height: int = 520) -> str | None:
    """Sortable table. columns: key, label and optional num, fmt ('3f'), strong, wrap, width,
    help, sort_by (row field used for sorting), empty_label (shown in grey when empty) and
    badge (row field with the status key; the cell is drawn as a coloured badge).
    With selectable=True, returns the id_key value of the selected row (or None)."""
    selected = (st.session_state.get(key) or {}).get("selected") if selectable else None
    result = _component(key=key, data={"rows": rows, "columns": columns, "selectable": selectable,
                                       "id_key": id_key, "status_styles": status_styles or {},
                                       "selected": selected, "max_height": max_height},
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
    {"key": "score", "label": "Score", "num": True, "fmt": "3f", "help": "Model score (simulated in the demo)"},
    {"key": "rank", "label": "Rank", "num": True, "help": "Position in the ranking (simulated in the demo)"},
    {"key": "assigned_for", "label": "Assigned for", "sort_by": "assigned_days",
     "help": "How long an open review has been with the reviewer"},
]

HISTORY_COLUMNS = [
    {"key": "when", "label": "When", "width": "16%"},
    {"key": "what", "label": "What", "wrap": True, "width": "40%"},
    {"key": "by", "label": "By", "width": "22%"},
    {"key": "status", "label": "Status", "width": "22%"},
]


def case_table(rows: list[dict], status_styles: dict, key: str, max_height: int = 520) -> str | None:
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
