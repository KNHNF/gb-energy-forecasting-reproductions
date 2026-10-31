# RESULT

## What changed

Added two files on branch `cloud/repro-facts-2026-11-01`: `docs/FACTS-FOR-ARTICLE.md` (the evidence file) and this `RESULT.md`. No code, data or result file was edited. Nothing was published, signed up to, or sent anywhere.

## What I read

`README.md`, the three subfolder READMEs, all files in the three `results/` folders, `tests/test_smoke.py`, `.github/workflows/tests.yml`, `make_summary_figure.py`, the header and split logic of `deng-2023-reproduction/src/02_bilstm_model.py`, the split logic of `bunn-ganesh-2021-2024-reproduction/src/03_bunn_regime_switching.py`, `.gitignore`, the git log, and the header rows of the committed Lucas paper-window CSVs. I did not read the other source scripts line by line, or the PDFs (not in the repo).

## Tests

Command: `python tests/test_smoke.py`.

First run, before installing the one dependency in `requirements.txt` (matplotlib was missing from this container):

```
ModuleNotFoundError: No module named 'matplotlib'
FAILED (errors=1)   (Ran 2 tests)
```

After `pip install matplotlib`:

```
saved /tmp/tmp7q2kv3mz/reported_vs_reproduced.png 70 KB
..
----------------------------------------------------------------------
Ran 2 tests in 1.960s

OK
```

The figure was written to a temporary folder by the test, so the committed PNG is unchanged. The test checks result file structure and figure generation only. It does not check any accuracy claim.

## What I could not check

* Any paper figure. The PDFs are not in the repo and I did not fetch them.
* Whether any README number is reproducible. Raw data for the main Lucas run, the Bunn run and the processed features are not committed, and fetching needs network, which I was told not to use.
* The Bunn training log (`bunn_train_log.txt`), which is git-ignored. The regime parameters quoted in the README (sigma2 0.33 and 929) are therefore unchecked.
* The pre-NONBM Bunn and Ganesh numbers and the first-attempt Deng numbers. They appear in README text only.
* The README's causal explanations (calmer prices, missing regressors, under-converged training). They are the author's inferences and no file tests them.
* Why 218 points count as extreme in a 2,000 point test set (Deng). Not investigated.

## Unverified claims and inconsistencies in the repo itself

* Author lists disagree between the root README and the Bunn and Deng subfolder READMEs (Bunn, Inekwe and MacGeehan versus Bunn, Andresen, Chen and Westgaard; Deng S. versus Deng Z.; Ganesh V.N. versus Ganesh S.). Fix before quoting.
* The Deng README calls 24.7% "a genuinely close match" to a 25 to 37% range; it is just outside it, and the attention model is worse than the baseline overall.
* The root README says "only one number matches its paper". That is about the three-panel figure. The subfolder READMEs also report near matches (Ganesh and Bunn RMSE 15.28 versus 14.5, Deng extreme gain 24.7% versus 25%), so be careful which statement the article cites.
* The 0.014% day-ahead error figure in the root README has no supporting file here.

## What needs the laptop

* Check the paper figures against the PDFs and fix the author lists.
* Rerun the three reproductions against `gb-bm-data` 0.2.0 (alignment fix), which needs network and the data layer.
* Locate `bunn_train_log.txt` and the pre-NONBM results if they should back the README.
* Decide whether to commit the Bunn raw data or a hash so the Deng run is reproducible from the repo.
