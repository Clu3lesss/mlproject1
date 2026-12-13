import sys

from src.components.data_injestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exceptions import CustomException
from src.logger import logging


class TrainingPipeline:
    def __init__(self):
        self.data_ingestion = DataIngestion()
        self.data_transformation = DataTransformation()
        self.model_trainer = ModelTrainer()

    def run_pipeline(self):
        try:
            logging.info("Starting the training pipeline")

            train_path, test_path = self.data_ingestion.initiate_data_ingestion()
            train_array, test_array, _ = (
                self.data_transformation.initiate_data_transformation(
                    train_path,
                    test_path,
                )
            )
            result = self.model_trainer.initiate_model_trainer(
                train_array,
                test_array,
            )

            logging.info("Training pipeline completed successfully")
            return result
        except Exception as e:
            logging.exception("Training pipeline failed")
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    TrainingPipeline().run_pipeline()