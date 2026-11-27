from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data=load_wine()
X=data.data
y=data.target

n_samples,n_features=X.shape
n_classes= len(data.target_names) #len(np.unique(y))
print("Number of samples:", n_samples)
print("Number of features:", n_features)
print("Number of classes:", n_classes)
print("Feature names:", list(data.feature_names))

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42,stratify=y)

scale=StandardScaler()
X_trainS=scale.fit_transform(X_train)
X_testS=scale.transform(X_test)

models={
    'KNN':KNeighborsClassifier(n_neighbors=5),
    'DecisionTree':DecisionTreeClassifier(max_depth=4,random_state=42),
    'RandomForset':RandomForestClassifier(n_estimators=100,random_state=42)
}

result=[]
for name,model in models.items():
    model.fit(X_trainS,y_train)
    acc=model.score(X_testS,y_test)
    result.append(f"Model: {name} and accuracy:{acc:.2f}")

results_df = pd.DataFrame(result)
print("\n", results_df.to_string(index=False))

accuracy=[]
k_values = list(range(1, 21))
for k in k_values:
    model=KNeighborsClassifier(n_neighbors=k)
    model.fit(X_trainS,y_train)
    accuracy.append(model.score(X_testS,y_test))

best_k = k_values[np.argmax(accuracy)]
print(f"\nBest k = {best_k} (Accuracy: {max(accuracy):.4f})")
plt.plot(k_values,accuracy,marker="o")
plt.xticks(k_values)
plt.xlabel("K Values")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy vs K")
plt.grid(True)
plt.show()