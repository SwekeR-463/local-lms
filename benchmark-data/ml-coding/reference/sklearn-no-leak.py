from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
def fit_and_score(X_train, y_train, X_test, y_test):
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))])
    pipe.fit(X_train, y_train)
    return float(pipe.score(X_test, y_test)), pipe
