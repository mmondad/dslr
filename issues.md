# Project Review Issues

## Critical

- [ ] Rename `Describe.py` to lowercase `describe.py`, as required by the subject. Remember to update `import Describe` in `histogram.py`.

- [ ] `df.dropna()` removes 349 students and incorrectly makes every numeric feature count `1251`. For example, Astronomy has `1568` valid values. Missing values must be removed independently for each numeric column. [Describe.py:17](/home/mmondad/Desktop/42_lab/dslr/Describe.py:17)

- [ ] The 25% and 75% calculations are incorrect and do not implement percentile interpolation. [Describe.py:69](/home/mmondad/Desktop/42_lab/dslr/Describe.py:69)

- [ ] Moving `matiere-model.txt` to the root broke the default path in `logreg_train.py`, which still searches inside `dslr_kh/`. [logreg_train.py:16](/home/mmondad/Desktop/42_lab/dslr/logreg_train.py:16)

## High

- [ ] `Describe.py` does not handle malformed CSV files, missing expected columns, empty datasets, or numeric columns containing no valid values.

- [ ] `matplotlib` and `seaborn` are not installed or declared in a dependency file, so visualization scripts currently fail during import.

- [ ] Histogram and scatter conclusions are hard-coded instead of being derived from the current dataset. [histogram.py:66](/home/mmondad/Desktop/42_lab/dslr/histogram.py:66), [scatter_plot.py:32](/home/mmondad/Desktop/42_lab/dslr/scatter_plot.py:32)

## Medium

- [ ] Histogram uses a fixed `2 x 2` grid and fails if the dataset contains more than four houses. [histogram.py:13](/home/mmondad/Desktop/42_lab/dslr/histogram.py:13)

- [ ] Histogram statistics crash if a house has no valid values for a subject.

- [ ] Scatter plot uses `pandas.Series.corr()`, which may be considered statistical heavy lifting during evaluation. [scatter_plot.py:28](/home/mmondad/Desktop/42_lab/dslr/scatter_plot.py:28)

- [ ] Scatter colorbar displays numeric category codes instead of house names. [scatter_plot.py:14](/home/mmondad/Desktop/42_lab/dslr/scatter_plot.py:14)

- [ ] Scatter generates all 78 feature combinations instead of one focused plot answering the subject question.

- [ ] Pair plot uses all 13 subjects and is slow and memory-heavy. `plt.show()` may also block in a headless evaluator. [pair_plot.py:31](/home/mmondad/Desktop/42_lab/dslr/pair_plot.py:31)

## Low

- [x] Root-level dataset paths now work after moving the teammate files and `datasets/` directory.

- [x] Generated plot directories, Python caches, `weights.json`, and `houses.csv` are now covered by `.gitignore`.

- [ ] Some generated files were already tracked before `.gitignore` was added. Git will continue tracking them until they are removed from the index with `git rm --cached`; review and untrack them before the final commit.

- [ ] `drop_duplicates()` silently changes the dataset even though the subject does not request duplicate removal. [Describe.py:18](/home/mmondad/Desktop/42_lab/dslr/Describe.py:18)

- [ ] Add a dependency file such as `requirements.txt` so the project environment is reproducible.

## Current status

The teammate files are syntactically valid, and moving them fixed their dataset-location problem. The section is still not evaluation-clean because `Describe.py` produces incorrect statistics, visualization dependencies are missing, and `logreg_train.py` still references the old feature-file location.
