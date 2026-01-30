from train_model import train_model
from evaluate_model import evaluate

print("======================================")
print(" UAS KLASIFIKASI SENTIMEN NAIVE BAYES ")
print(" Nama : Lailatul Isna")
print("======================================\n")

X_test, y_test = train_model()
evaluate(X_test, y_test)
