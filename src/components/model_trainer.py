import os
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.exceptions import CustomException
from src.logger import logging
from src.utils import evaluate_model, save_object


MODEL_PARAMS = {
    "Random Forest": {
        "n_estimators": [50, 100],
        "max_depth": [None, 10],
        "min_samples_split": [2, 5],
    },
    "Decision Tree": {
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
    },
    "Gradient Boosting": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3],
    },
    "Linear Regression": {},
    "Ridge": {"alpha": [0.1, 1.0, 10.0]},
    "Lasso": {"alpha": [0.001, 0.01, 0.1]},
    "ElasticNet": {
        "alpha": [0.01, 0.1, 1.0],
        "l1_ratio": [0.2, 0.5, 0.8],
    },
    "AdaBoost": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1, 1.0],
    },
    "CatBoost": {
        "iterations": [100, 200],
        "depth": [4, 6],
        "learning_rate": [0.03, 0.1],
    },
    "XGBoost": {
        "n_estimators": [50, 100],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
    },
}


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_training_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]
            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            models = {
                "Random Forest": RandomForestRegressor(random_state=42),
                "Decision Tree": DecisionTreeRegressor(random_state=42),
                "Gradient Boosting": GradientBoostingRegressor(random_state=42),
                "Linear Regression": LinearRegression(),
                "Ridge": Ridge(),
                "Lasso": Lasso(max_iter=10000),
                "ElasticNet": ElasticNet(max_iter=10000),
                "AdaBoost": AdaBoostRegressor(random_state=42),
                "CatBoost": CatBoostRegressor(
                    verbose=False,
                    random_state=42,
                    allow_writing_files=False,
                ),
                "XGBoost": XGBRegressor(
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=1,
                ),
            }

            model_scores = {
                name: evaluate_model(
                    model,
                    MODEL_PARAMS[name],
                    X_train,
                    y_train,
                    name,
                )
                for name, model in models.items()
            }
            best_model_name = max(model_scores, key=model_scores.get)
            best_model = models[best_model_name]
            best_model_score = model_scores[best_model_name]
            test_score = r2_score(y_test, best_model.predict(X_test))

            save_object(
                self.model_training_config.trained_model_file_path,
                best_model,
            )

            print("Model cross-validation R2 scores:")
            for name, score in model_scores.items():
                print(f"{name}: {score:.4f}")
            print(
                f"Best model: {best_model_name} "
                f"(CV R2: {best_model_score:.4f}, "
                f"test R2: {test_score:.4f})"
            )

            logging.info(
                "Saved best model %s with CV R2 %.4f and test R2 %.4f",
                best_model_name,
                best_model_score,
                test_score,
            )
            return (
                best_model_name,
                best_model_score,
                self.model_training_config.trained_model_file_path,
            )
        except Exception as e:
            raise CustomException(e, sys) from e