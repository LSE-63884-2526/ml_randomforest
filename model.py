import numpy as np
import pandas as pd

def my474_predict(X, fitted_object):
    X = X.copy()
    X["faminc_new"] = X["faminc_new"].replace("Prefer not to say", np.nan)
    X["pew_churatd"] = X["pew_churatd"].replace("Don't know", np.nan)
    proba = fitted_object.predict_proba(X)[:, 1]
    return np.clip(proba, 0, 1)