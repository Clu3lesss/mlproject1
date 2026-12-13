#imports
import os
import sys
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer  
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from src.utils import save_object

from src.exceptions import CustomException
from src.logger import logging

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path=os.path.join('artifacts', "preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        '''
        Data transformation function
        '''
        try:
            numerical_features = ['reading score','writing score']
            catagorical_features = ['gender'
                                    ,'race/ethnicity'
                                    ,'parental level of education'
                                    ,'lunch'
                                    ,'test preparation course']

            num_pipeline = Pipeline(
                steps=[
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scalar', StandardScaler())
                ]
            )
            logging.info("numerical scaling completed")
            cat_pipeline = Pipeline(
                steps=[
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    ('one_hot_encoder', OneHotEncoder()),
                    ('scalar', StandardScaler(with_mean=False))
                ]
            )
            logging.info("catagorical encoding completed")
            preprocessor = ColumnTransformer(
                [
                    ("num_pipeline", num_pipeline, numerical_features),
                    ("cat_pipeline", cat_pipeline, catagorical_features)
                ]
            )

            return preprocessor
        except Exception as e:
            raise CustomException(e,sys) 

    def initiate_data_transformation(self,train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info("Read train and test data completed")

            preprocessing_obj=self.get_data_transformer_object()
            logging.info("Obtaining preprocessor")

            #initialize input and target columns
            target_column_name = "math score"
            numerical_columns = ['reading score','writing score']
            #train data
            input_features_train_df = train_df.drop(columns=target_column_name, axis=1)
            target_features_train_df = train_df[target_column_name]

            #test data
            input_features_test_df = test_df.drop(columns=target_column_name, axis=1)
            target_features_test_df = test_df[target_column_name]

            logging.info("applying transformation object on trai and test data")

            input_features_train_array = preprocessing_obj.fit_transform(input_features_train_df)
            input_features_test_array = preprocessing_obj.transform(input_features_test_df)

            train_array = np.c_[
                input_features_train_array, np.array(target_features_train_df)
            ]
            test_array = np.c_[
                input_features_test_array, np.array(target_features_test_df)
            ]

            logging.info("train and test arrays saved successfully")

            save_object(
                file_path = self.data_transformation_config.preprocessor_obj_file_path,
                obj = preprocessing_obj
            )

            return (
                train_array,
                test_array,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            raise CustomException(e, sys) from e
