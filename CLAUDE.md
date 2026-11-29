# CLAUDE.md – MSADS Advanced Computer Vision Team Project

## What this project is
"Seeing Is Not Believing: AI-Generated Image Detection and Forgery Localization."
Two vision tasks: (1) real vs AI-generated image classification, (2) pixel-level forgery localization.
Each task needs two or more competing models. Deliverables: code, EDA, evaluation, deployment prototype,
final report, and presentation deck. All deliverables in **English**.
Use placeholders (`<Author 1>`, `<Author 2>`, ...) wherever team member names are needed in the report and slides.

**The full plan is in `docs/PROJECT_SPEC.md`. Read it at the start, and re-read the relevant phase
section before starting each phase.**

## Environment
- Kaggle credentials are configured in `~/.kaggle/access_token`. Use the `kaggle` CLI directly.
  Never print, copy, or commit the token.
- Use a Python virtual environment inside this folder (`.venv/`).

## Ground rules (these override everything else)
1. **Never fabricate results.** Every number in the report and slides must come from a file in `results/`
   produced by code in this repo. If an experiment fails or is skipped, say so honestly.
2. **Attribute all reused code.** Put `# Adapted from: <URL>` at the top of any file that adapts external code,
   and keep `docs/REFERENCES.md` updated with code sources, datasets, and papers.
3. **Verify, don't assume.** Dataset IDs, folder layouts, and APIs in the spec may have changed. Inspect data
   after download and adapt. If a dataset is unavailable, choose the closest open alternative and document it.
4. **Smoke-test first.** Run every script on a tiny subset (~200 images, 1 epoch) before full training.
5. **Fit the compute.** Check hardware first (`nvidia-smi`, MPS, or CPU). Scale data size, resolution,
   batch size, and epochs to finish in reasonable time. Record choices in `configs/`.
6. **Reproducibility.** Fixed seeds, YAML configs, pinned `requirements.txt`, metrics saved to `results/`.
7. **Never commit** `data/`, `checkpoints/`, `.venv/`, or credentials. Keep `.gitignore` up to date.
8. **Ask me only when truly blocked** (manual login needed, scope-changing decision). Otherwise keep going.

## How to work
- Keep `PROGRESS.md` updated after every phase: done / running / next / known issues.
  When a new session starts, read `PROGRESS.md` first and continue from where it left off.
- Commit to git at the end of each phase.
- Run long training in the background with logs in `logs/`; work on other phases meanwhile.
- If a metric looks suspicious (e.g. ~100% accuracy), check for leakage or dataset bias before moving on.
- Prefer simple, well-commented code; the team must be able to explain it in the presentation.
