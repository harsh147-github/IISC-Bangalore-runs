# Traceability audit of report v2 (results/report/report.md)

Method: every file path cited in report.md was extracted and compared with the files added or changed on branch fixes-22dec relative to main.

- 29 cited files were written in this goal (all_seeds_5/*, timing/retimed/*, timing/per_epoch_5seeds.csv, timing/breakeven_preregistered_5seeds.csv, report/v2/*, balanced/*, uncertainty/*, report/figures_5seeds/*).
- report/floor_check.csv was regenerated in this goal by make_figures_5seeds.py; its content is byte-identical to the earlier file, so git shows no change.
- Cited inputs that are not results of this goal: config.yaml (material, limits), results/truth.json and data/truth.npz (the exhaustive sweep of 1,398,080 stacks that defines the true optima; deterministic reference data, not recomputed), results/preregistration.md and results/exploratory.md (documents).
- Computed in text, not typed: all accuracy, decision, design, flag, break-even and training-cost numbers are formatted from the CSV/JSON files above by make_report_v2.py.
- Not changed by design: report_v1_3seeds.html / .md are the preserved 3-seed version (the goal requires keeping it); they carry the earlier figures.
