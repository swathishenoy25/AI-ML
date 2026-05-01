# AI QA Learning Journey

## Day 1 — ML Model Testing with PyTest
- Trained a Random Forest classifier on the Iris dataset
- Wrote 5 test cases validating accuracy, output shape, classes, nulls, and determinism
- Tools: Python, PyTest, scikit-learn

## Day 2 — Edge Case Testing & Model Robustness

### What I tested
- Model determinism — same input always returns same output
- Extreme values — model handles inputs like 999 gracefully
- Zero values — model handles all-zero inputs without crashing
- Negative values — model handles negative inputs without crashing
- Prediction confidence — probabilities sum to 1.0 for every sample
- NaN input — model should reject missing values (found a bug, fixed it)
- Wrong number of features — model rejects incorrect input shape
- Per class accuracy — model performs equally across all 3 flower species
- Wrong data type — model rejects string inputs

### Bug found & fixed
**Bug:** Random Forest silently accepted NaN input and returned a prediction without any warning

**Risk:** In production, predictions on incomplete data would be silently wrong with no way to detect it

**Fix:** Added `validate_input()` function in `model.py` that raises a `ValueError` when NaN values are detected before the input reaches the model

### Tools used
Python · PyTest · scikit-learn · NumPy
