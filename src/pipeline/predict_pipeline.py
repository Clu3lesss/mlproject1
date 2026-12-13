import os

import dill
import pandas as pd


class PredictPipeline:
    FEATURE_COLUMNS = [
        "gender",
        "race/ethnicity",
        "parental level of education",
        "lunch",
        "test preparation course",
        "reading score",
        "writing score",
    ]

    def __init__(self, artifacts_dir="artifacts"):
        model_path = os.path.join(artifacts_dir, "model.pkl")
        preprocessor_path = os.path.join(artifacts_dir, "preprocessor.pkl")

        with open(model_path, "rb") as model_file:
            self.model = dill.load(model_file)
        with open(preprocessor_path, "rb") as preprocessor_file:
            self.preprocessor = dill.load(preprocessor_file)

    def predict(self, features):
        missing_columns = set(self.FEATURE_COLUMNS) - set(features)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required prediction fields: {missing}")

        input_frame = pd.DataFrame(
            [{column: features[column] for column in self.FEATURE_COLUMNS}],
            columns=self.FEATURE_COLUMNS,
        )
        transformed_features = self.preprocessor.transform(input_frame)
        return self.model.predict(transformed_features)
