import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

digits = load_digits()
X = digits.data
y = digits.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca_2 = PCA(n_components=2)
X_pca2 = pca_2.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca2[:, 0], y=X_pca2[:, 1], hue=y, palette='tab10', s=50)
plt.title('Digits Dataset - 2D PCA')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(title='Digit')
plt.show()

pca_95 = PCA(n_components=0.95)
pca_95.fit(X_scaled)
print("Components needed for 95% variance:", pca_95.n_components_)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler_split = StandardScaler()
X_train_scaled = scaler_split.fit_transform(X_train)
X_test_scaled = scaler_split.transform(X_test)

pca_split = PCA(n_components=0.95)
X_train_pca = pca_split.fit_transform(X_train_scaled)
X_test_pca = pca_split.transform(X_test_scaled)

knn_orig = KNeighborsClassifier()
t0 = time.time()
knn_orig.fit(X_train_scaled, y_train)
pred_orig = knn_orig.predict(X_test_scaled)
t_orig = time.time() - t0
acc_orig = accuracy_score(y_test, pred_orig)

knn_pca = KNeighborsClassifier()
t0 = time.time()
knn_pca.fit(X_train_pca, y_train)
pred_pca = knn_pca.predict(X_test_pca)
t_pca = time.time() - t0
acc_pca = accuracy_score(y_test, pred_pca)

print(f"Original (64 features) -> Accuracy: {acc_orig:.4f} | Time: {t_orig:.5f}s")
print(f"PCA (95% variance, {pca_split.n_components_} features) -> Accuracy: {acc_pca:.4f} | Time: {t_pca:.5f}s")