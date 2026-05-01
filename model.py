from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import numpy as np

def validate_input(input_data):
    if np.isnan(input_data).any():
        raise ValueError("Input contains NaN values — prediction aborted")

def get_model_and_data():
    data=load_iris()
    X,y =data.data, data.target

    X_train, x_test, y_train, y_test =train_test_split(X,y,test_size=0.2, random_state=42)
    model=RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model, x_test, y_test
