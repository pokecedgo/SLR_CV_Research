# Reproducing a result

Every number in `RESULTS.md` traces back to a config file plus a commit.

1. `results/run_info_<stem>.json` -- one per grid, named after the grid's
   results file (`run_info_results_attack.json` for `results_attack.csv`) --
   records the config path, the git commit, library versions and the device.
2. `results/results*.csv` has one row per run, including the seed, the split
   name, the model and the timings.
3. The config named in that file fixes everything else: subsets, splits,
   seeds, training budget.

```bash
git checkout <commit from run_info_<stem>.json>
make setup-locked
make metadata && make extract
make grid CONFIG=<config from run_info_<stem>.json>
```

Seeds are fixed everywhere, and the model is constructed *after* seeding, so a
rerun on the same hardware reproduces the numbers exactly. This has been checked:
on 2026-12-17, 75 signer-ID runs were repeated on the original Mac and every
accuracy and EER matched. Across hardware,
expect small floating-point differences; the conclusions are far larger than
that drift.

The loader uses that determinism. The main grid's single signer-ID split is also
fold 1 of `configs/signer_folds.yaml`, so both files contain those 45 runs;
`load_all_results` keeps one copy. Row counts in `results*.csv` therefore add up
to more than the run count in `RESULTS.md`.

## What is not reproducible from this repo alone

The LSA64 videos. They are CC BY-NC-SA 4.0 and not redistributed here; download
them from the official page with `make download`.
