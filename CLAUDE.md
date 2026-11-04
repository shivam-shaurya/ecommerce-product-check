# ShelfReady — rules for every session
- Project brief: PROJECT_BRIEF.md. Re-read the sections for the current phase before working.
- Living guide: docs/GUIDE.md. After EVERY change to code, config, data or results:
  1. Update the affected module section in plain language (what it does, why, DIP concept, file/function).
  2. Update "Current status & phase checklist".
  3. Regenerate "Results snapshot" with `python scripts/update_results_snapshot.py` (never type numbers by hand).
  4. Add a Change Log entry at the top: date, what changed, why, files touched, how to verify.
- Never fabricate metrics, dataset facts, licences or marketplace rules.
- One phase at a time; plan first, wait for approval, stop after each phase and report against its acceptance criteria.
- CPU-friendly, seeded, cached. Ask before >1 GB downloads or heavy new dependencies.
- Commit after each completed step.
- Commands: setup `pip install -r requirements.txt` | tests `pytest -q` | full pipeline `python scripts/run_all.py` (quick: `--quick`) | demo `streamlit run app/streamlit_app.py`
