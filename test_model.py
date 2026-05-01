from model import get_model_and_data
import numpy as np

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