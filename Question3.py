from sklearn.datasets import make_blobs
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

X, _ = make_blobs(n_samples=200, centers=[[25, 20], [25, 80], [55, 50], [85, 20], [85, 80]],
cluster_std=6, random_state=3)

inertia=[]
kVal=list(range(1,11))

for k in kVal:
    model=KMeans(n_clusters=k,random_state=42)
    model.fit(X)
    inertia.append(model.inertia_)

plt.scatter(kVal,inertia,marker='o')
plt.xticks(range(1,11))
plt.show()

print("K=5 is best")

final_model=KMeans(n_clusters=5,random_state=42)

labels = final_model.fit_predict(X)
centroids=final_model.cluster_centers_

centroid_df = pd.DataFrame(centroids, columns=['Annual_Income', 'Spending_Score'])
print(centroid_df)

# plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=50)
cluster_names = {
    0: 'Budget-Conscious',
    1: 'Impulsive Shoppers',
    2: 'Standard Customers',
    3: 'Careful High-Earners',
    4: 'VIP / Champions'
}

named_labels = pd.Series(labels).map(cluster_names)

sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=named_labels, palette='viridis', s=60)

plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, label='Centroids')

plt.title('K-Means Clusters (k=5)')
plt.legend()
plt.show()