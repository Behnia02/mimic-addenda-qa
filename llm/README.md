# LLM demo

Prototype for the defence. Separate venv (llm/requirements.txt). No MIMIC text in the repo: MIMIC-derived outputs stay in <processed>/demo/ on the local machine.

## Run the app

From the `llm/` folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
streamlit run app/main.py
```

If conda is active, run `conda deactivate` before activating the venv, or call the venv's Python directly (`.venv/bin/python -m ...`).

Tests (from the repo root): `llm/.venv/bin/python -m pytest -q llm/tests`

The app starts from the synthetic seed `examples/demo_cases.json` and writes its working copy to `.demo_state/` (not in git). **Reset demo data** in the sidebar starts again from the seed.

## Structure

| Path | What it is |
|---|---|
| `core/cases.py`, `core/workflow.py` | Case format, storage and all status changes (D2, see `docs/case_format.md`) |
| `app/main.py` | Entry point: sidebar with role switch, routes to the screens |
| `app/screen1.py` | QA manager: KPIs, lanes (open and resolved items), reviews in progress, queue with status filter, assign / unassign |
| `app/screen2.py` | Reviewer: my cases and blind review (report text only, verdict locked after saving) |
| `app/screen3.py` | Reviewer: reveal (locked blind verdict, highlighted passages, U1 placeholder, checklist reactions), findings with lanes and flags, change reason, submit |
| `app/screen4.py` | Lane owner: open findings of one lane, owner decision, resolve (case closed after the last finding) |
| `tests/` | Workflow tests and app smoke tests (synthetic data only) |

## Roles (sidebar)

- **QA manager** – screen 1
- **Reviewer** (names in `core/demo_config.py`) – screen 2, then screen 3 after the blind verdict
- **Lane owner** (choose a lane) – screen 4

## Not built yet (waiting for other tasks)

U1 content (B9, C1 F1), final checklist content (B1), rule for "outcome changed" (C1 F2), catalogue and addendum draft (B4, B5), the LLM calls (D7–D10), planning / fairness / model-health KPIs (B8), MIMIC queue (D3) and public mode (D13).
