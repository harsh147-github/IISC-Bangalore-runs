# Exploratory items and changes made after results existed

The preregistration (`preregistration.md`) is unchanged. These came later:

1. 3 seeds (0, 1, 2) instead of 5; the h^3 ablation has seed 0 only.
2. Seed 0 of FREQ (full, hold) and V2 (full, hold) was trained on a laptop CPU, everything else on Kaggle Tesla T4s.
3. Training cost is median seconds per epoch x epochs trained, not wall-clock totals (which include
   resumes, a crash and other load).
4. Break-even uses the seed-0 per-epoch cost (not the longest of five seeds); a query is deflection fields
   and f1 for one lay-up under 20 loads (no ply index); a second row assumes T4 training with laptop queries;
   a batched Ritz timing was added so the batched operator has a like-for-like reference.
5. Absolute-error check for the load families (`report/absolute_errors.csv`).
