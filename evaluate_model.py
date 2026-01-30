import joblib
from sklearn.metrics import classification_report, confusion_matrix

def evaluate(X_test, y_test):
    model = joblib.load("model_naive_bayes.pkl")

    y_pred = model.predict(X_test)

    print("=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred))

    print("=== CONFUSION MATRIX ===")
    print(confusion_matrix(y_test, y_pred))
