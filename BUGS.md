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

## 4. Training crashed when the target had missing values
- **Symptom:** `ValueError: Input contains NaN` in `mean_absolute_error`.
- **Cause:** The imputer only fills the features (X). Rows with an empty target reached the train/test split.
- **Fix:** Drop rows with a missing target at the start of `train_baseline` (`dropna(subset=[target])`).
- **Prevention:** Added a regression test.

## 5. Dates with different formats became NaN
- **Symptom:** `extract_date_features` returned NaN for `2024-03-10` when the first row was `2024-01-05 14:30`.
- **Cause:** `pd.to_datetime` infers the format from the first value and applies it to all rows. Rows with another format failed, and `errors='coerce'` silently turned them into NaN.
- **Fix:** Use `format='mixed'` so each value is parsed on its own.

## 6. 2026-12-04 – SHAP could not get feature names
**Error:** `AttributeError: Estimator extract does not provide get_feature_names_out`
**Cause:** the date `FunctionTransformer` did not know the names of the columns it creates.
**Fix:** added `date_feature_names` and passed it as `feature_names_out`.

## Lessons learned
- In Python, indentation defines the program logic: two of these bugs came from it.
- Silent failures (no output, hidden NaN) are the most dangerous: always check the results.
- Every fixed bug should get a test so it can't come back.