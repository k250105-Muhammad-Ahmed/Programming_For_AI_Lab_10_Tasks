from sklearn.metrics import confusion_matrix,classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import pandas as pd

def confusion(y_true, y_pred):
    TP = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    TN = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    FP = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    FN = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    print(f"TP: {TP} | TN: {TN} | FP: {FP} | FN: {FN}")
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP)
    recall = TP / (TP + FN)
    f1 = 2 * precision * recall / (precision + recall)
    print(f"Accuarcy: {round(accuracy,2)} | Precision: {round(precision,2)} | Recall: {round(recall,2)} | f1: {round(f1,2)}")

df=load_breast_cancer()
X=df.data
y=df.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=DecisionTreeClassifier(max_depth=4,random_state=42)

model.fit(X_train,y_train)

y_pred=model.predict(X_test)

confusion(y_test,y_pred)

print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred))

# recall TP/TP+FN FN is in denominator so maximizing recall directly minimize the missed cancer case