from model import get_model_and_data
import numpy as np
import pytest

model,X_test, y_test = get_model_and_data()

def test_model_accuracy():
    accuracy = model.score(X_test, y_test)
    assert accuracy >= 0.80

def test_output_shape():
    predictions = model.predict(X_test)
    assert predictions.shape == (len(X_test),)

def test_output_classes():
    predictions = model.predict(X_test)
    unique_classes = set(predictions)
    assert unique_classes.issubset({0, 1, 2})

def test_no_null_predictions():
    predictions = model.predict(X_test)
    assert not any (p is None for p in predictions)

def test_prediction_on_single_sample():
    sample = X_test[0].reshape(1, -1)
    prediction = model.predict(sample)
    assert prediction [0] in [0, 1, 2], f"Unexpected class predicted: {prediction}"

def test_model_determinism():
    # Same input should always give same output
    prediction_1 = model.predict(X_test)
    prediction_2 = model.predict(X_test)
    assert list(prediction_1) == list(prediction_2)

def test_extreme_values():
    # Model should still return a valid class for extreme inputs
    extreme_input = np.array([[999, 999, 999, 999]])
    prediction = model.predict(extreme_input)
    assert prediction[0] in [0, 1, 2]

def test_zero_values():
    # Model should handle all-zero inputs without crashing
    zero_input = np.array([[0, 0, 0, 0]])
    prediction = model.predict(zero_input)
    assert prediction[0] in [0, 1, 2]

def test_negative_values():
    # Model should handle negative inputs without crashing
    negative_input = np.array([[-1, -1, -1, -1]])
    prediction = model.predict(negative_input)
    assert prediction[0] in [0, 1, 2]

def test_prediction_confidence():
    # Model should return a probability for each class
    probabilities = model.predict_proba(X_test)
    assert probabilities.shape == (len(X_test), 3)  # 3 classes
    # All probabilities should sum to 1 for each sample
    sums = probabilities.sum(axis=1)
    assert all(abs(s - 1.0) < 0.001 for s in sums)

def test_nan_input():
    nan_input = np.array([[np.nan, 1.0, 2.0, 3.0]])
    with pytest.raises(Exception):
        model.predict(nan_input)

def test_wrong_number_of_features():
    wrong_input = np.array([[1.0, 2.0, 3.0]])  # 3 features instead of 4
    with pytest.raises(Exception):
        model.predict(wrong_input)

def test_nan_input():
    from model import validate_input
    nan_input = np.array([[np.nan, 1.0, 2.0, 3.0]])
    with pytest.raises(ValueError):
        validate_input(nan_input)
    print(nan_input)

def test_wrong_data_type():
    string_input = np.array([["a", "b", "c", "d"]])
    with pytest.raises(Exception):
        model.predict(string_input)