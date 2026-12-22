"""Reproduction of the supplied Week 3 Hands-On Code Walkthrough."""
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, mean_absolute_error

# Classification walkthrough: Iris dataset
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
classifiers = [
    LogisticRegression(max_iter=1000),
    KNeighborsClassifier(n_neighbors=5),
    SVC(kernel="rbf"),
]
for estimator in classifiers:
    model = make_pipeline(StandardScaler(), estimator)
    model.fit(X_train, y_train)
    print(type(estimator).__name__, "accuracy:", round(accuracy_score(y_test, model.predict(X_test)), 4))

# Regression walkthrough: Diabetes teaching dataset
X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42
)
regressors = [
    LinearRegression(),
    make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression()),
]
for model in regressors:
    model.fit(X_train, y_train)
    print(type(model).__name__, "MAE:", round(mean_absolute_error(y_test, model.predict(X_test)), 3))
