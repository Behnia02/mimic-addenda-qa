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

## Not built

- U1 panel, "What the model reacted to" (B9, C1 F1): placeholder on screen 3, not connected.
- Rule for "outcome changed" (C1 F2): stated by the reviewer.
- Capacity slider (D3): the queue is fixed at the top 10 %.
- Rates per patient group: not shown in the demo, because small groups could reveal counts below 10.


## Demo data: order of the steps

1. `llm/pipeline/build_mimic_cases.py` (modelling environment): selects the demo cases → `<processed>/demo/mimic_cases.json` (format 0.2).
2. `scripts/23_llm_enrich.py` (local LLM): adds the checklist points and the report data → format 0.3.
3. `llm/pipeline/seed_demo_reviews.py --in <file from step 2>` (llm environment): adds simulated reviews → `…_seeded.json`. The header then says "simulated reviews"; say so in the recording and the thesis (B11).

Run step 3 again whenever step 1 or 2 changes. The final seed comes after the model choice (WP7). Running step 3 on a 0.2 file works for UI development, but prints a note.
