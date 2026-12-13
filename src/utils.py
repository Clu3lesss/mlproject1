import os
import sys

import dill
from sklearn.metrics import r2_score

from src.exceptions import CustomException


def evaluate_model(model, X_train, y_train, X_test, y_test):
    try:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        return r2_score(y_test, predictions)
    except Exception as e:
        raise CustomException(e, sys) from e


def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
    except Exception as e:
        raise CustomException(e, sys) from e