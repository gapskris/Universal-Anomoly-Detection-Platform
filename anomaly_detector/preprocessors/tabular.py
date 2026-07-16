import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

class TabularPreprocessor:
    """
    Handles scaling of numerical features, imputation of missing values,
    and one-hot encoding of categorical features.
    """
    def __init__(self, numeric_strategy='median', scale_data=True):
        self.numeric_strategy = numeric_strategy
        self.scale_data = scale_data
        self.preprocessor = None
        self.feature_names = None
        self.is_fitted = False

    def fit(self, df: pd.DataFrame, exclude_cols=None):
        if exclude_cols is None:
            exclude_cols = []

        feature_cols = [col for col in df.columns if col not in exclude_cols]
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

        num_steps = [('imputer', SimpleImputer(strategy=self.numeric_strategy))]
        if self.scale_data:
            num_steps.append(('scaler', StandardScaler()))
        numeric_transformer = Pipeline(steps=num_steps)

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_cols),
                ('cat', categorical_transformer, categorical_cols)
            ],
            remainder='drop'
        )

        self.preprocessor.fit(df[feature_cols])
        self.is_fitted = True

        try:
            self.feature_names = self.preprocessor.get_feature_names_out().tolist()
        except AttributeError:
            self.feature_names = numeric_cols + list(
                self.preprocessor.named_transformers_['cat']
                .named_steps['onehot']
                .get_feature_names_out(categorical_cols)
            )

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("The preprocessor must be fitted before calling transform.")
        return self.preprocessor.transform(df)

    def fit_transform(self, df: pd.DataFrame, exclude_cols=None) -> np.ndarray:
        self.fit(df, exclude_cols)
        return self.transform(df)
