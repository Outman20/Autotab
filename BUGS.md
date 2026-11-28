# Bug Log

A record of bugs found during development, their root cause and how they were fixed.

## 1. `detect_column_types` returned only the last column
- **Symptom:** On a 3-column DataFrame, the function returned `{'date': 'datetime'}` only.
- **Cause:** The `if/elif/else` block was indented outside the `for` loop, so it ran once, after the loop, using the last column.
- **Fix:** Indented the block inside the loop.
- **Prevention:** Added the regression test `test_detect_column_types_returns_all_columns`.

## 2. CLI ran without output or errors
- **Symptom:** `python -m autotab.cli train ...` finished silently.
- **Cause:** The `if __name__ == "__main__":` block was indented inside `main()`, so `main()` was never called.
- **Fix:** Moved the block to module level.

## 3. Model saved in the wrong location
- **Symptom:** The model was saved as `models.joblib` in the project root instead of `models/model.joblib`.
- **Cause:** Typo in the default value of the `--output` argument.
- **Impact:** The file was not covered by `.gitignore` and could have been committed.
- **Fix:** Corrected the default path and deleted the stray file.

## Lessons learned
- In Python, indentation defines the program logic: two of three bugs came from it.
- Every fixed bug should get a test so it can't come back.