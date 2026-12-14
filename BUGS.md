# Bug Fix Documentation – Malligai Fibernet ML Project

## Overview
Six intentional bugs were identified and fixed in the machine learning utility module (`ml_utils.py`). Unit tests were created using pytest to verify each correction.

## Bug 1: Label Normalization
- **Problem:** Label encoding failed when input contained uppercase letters or extra spaces.
- **Cause:** Dictionary lookup was case-sensitive and did not remove whitespace.
- **Fix:** Applied `strip()` and `lower()` before dictionary lookup.
- **Verification:** Label normalization tests passed.

## Bug 2: Data Leakage in Scaling
- **Problem:** StandardScaler was fitted using the entire dataset before splitting.
- **Cause:** Test data influenced the scaling parameters.
- **Fix:** Split the dataset first and fit the scaler only on training data.
- **Verification:** Training data scaling test passed.

## Bug 3: Threshold Equality
- **Problem:** Probability values equal to the threshold were classified as 0.
- **Cause:** Used the `>` operator instead of `>=`.
- **Fix:** Changed the comparison to `p >= threshold`.
- **Verification:** Default and custom threshold tests passed.

## Bug 4: Incorrect Confusion Counts
- **Problem:** Confusion matrix values were calculated incorrectly.
- **Cause:** Incorrect classification conditions for TP, TN, FP and FN.
- **Fix:** Corrected the conditions for all four metrics.
- **Verification:** Confusion count tests passed.

## Bug 5: Precision and Recall Division by Zero
- **Problem:** Division by zero occurred when precision or recall denominators were zero.
- **Cause:** Missing zero-denominator handling.
- **Fix:** Return 0.0 when the respective denominator is zero.
- **Verification:** Precision and recall tests passed.

## Bug 6: Incorrect F1-Score
- **Problem:** F1-score was calculated using the arithmetic mean instead of the harmonic mean.
- **Cause:** Incorrect mathematical formula.
- **Fix:** Implemented the correct harmonic mean formula with zero-division handling.
- **Verification:** F1-score tests passed.

## Testing Summary
- Testing framework: pytest
- Total test cases: 15
- Passed: 15
- Failed: 0

## Conclusion
All six intentional bugs were successfully corrected and verified through automated unit testing. The updated ML utility module provides more reliable preprocessing and evaluation functions.