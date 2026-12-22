# Traceability audit of report v2 (results/report/report.md)

Method: every file path cited in report.md was extracted and compared with the files added or changed on branch fixes-22dec relative to main.

- 29 cited files were written in this goal (all_seeds_5/*, timing/retimed/*, timing/per_epoch_5seeds.csv, timing/breakeven_preregistered_5seeds.csv, report/v2/*, balanced/*, uncertainty/*, report/figures_5seeds/*).
- report/floor_check.csv was regenerated in this goal by make_figures_5seeds.py; its content is byte-identical to the earlier file, so git shows no change.
- Cited inputs that are not results of this goal: config.yaml (material, limits), results/truth.json and data/truth.npz (the exhaustive sweep of 1,398,080 stacks that defines the true optima; deterministic reference data, not recomputed), results/preregistration.md and results/exploratory.md (documents).
- Computed in text, not typed: all accuracy, decision, design, flag, break-even and training-cost numbers are formatted from the CSV/JSON files above by make_report_v2.py.
- Version 1 removed from the branch at the user's instruction: report_v1_3seeds.html / .md and report_v1_3seeds_original.html / .md were deleted from fixes-22dec so that report v2 is the only report. They remain in git history (earlier commits of this branch, e.g. 2a2ae72; main has the first 3-seed report as report.html) and as untracked local copies in results/report/. This replaces the goal text's requirement to keep report_v1_3seeds.html.

## Scan of typed numeric literals in make_report_v2.py (lines 150 onward)

Every literal with a unit or percent sign was listed and read. All of them are fixed problem definitions or preregistered thresholds, none is a measured result:
- limits and ply set: 1.06 mm, 90 Hz, 0.125 mm, 6 to 20 plies, 20 design loads (config.yaml);
- data design: 2,000 lay-ups x 40 loads, validation 200 x 10, 2,000 near-limit plates within ±20% (config.yaml, src/evaluate.py defaults);
- preregistered pass lines: median ≤ 1% and 95th ≤ 5% (A), false-feasible 1%, M6 flag 3, frequency 0.5% / 2% (results/preregistration.md);
- method constants: 300 re-checked plates per ply count (src/design.py), FE mesh 64 x 32, 8 training threads (runs/V2_full_s0/done.json), 5 seeds.
No measured number (error, rate, time, count of runs) is typed in the script; those are all formatted from the CSV/JSON files listed above.
