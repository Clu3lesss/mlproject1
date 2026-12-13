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
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.exceptions import CustomException
from src.logger import logging
from src.utils import evaluate_model, save_object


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
                "Lasso": Lasso(),
                "ElasticNet": ElasticNet(),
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
                name: evaluate_model(model, X_train, y_train, X_test, y_test)
                for name, model in models.items()
            }
            best_model_name = max(model_scores, key=model_scores.get)
            best_model = models[best_model_name]
            best_model_score = model_scores[best_model_name]

            save_object(
                self.model_training_config.trained_model_file_path,
                best_model,
            )

            print("Model R2 scores:")
            for name, score in model_scores.items():
                print(f"{name}: {score:.4f}")
            print(
                f"Best model: {best_model_name} "
                f"(R2 score: {best_model_score:.4f})"
            )

            logging.info(
                "Saved best model %s with R2 score %.4f",
                best_model_name,
                best_model_score,
            )
            return (
                best_model_name,
                best_model_score,
                self.model_training_config.trained_model_file_path,
            )
        except Exception as e:
            raise CustomException(e, sys) from e