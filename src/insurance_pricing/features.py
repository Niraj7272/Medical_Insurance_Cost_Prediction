import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin

class InsuranceFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        X["age_squared"] = X["age"] ** 2

        X["bmi_squared"] = X["bmi"] ** 2

        X["smoker_age_interaction"] = (
            X["age"] * (X["smoker"] == "yes").astype(int)
        )

        return X
