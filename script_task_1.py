import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.ticker import (
    MaxNLocator,
)  # used to get nice integer axis labels, see https://stackoverflow.com/a/34880501/12734641
import matplotlib.cm as cm

from sklearn.datasets import make_blobs
from sklearn.metrics import (
    silhouette_samples,
    silhouette_score,
    completeness_score,
    homogeneity_score,
)
from sklearn.cluster import KMeans
from sklearn_extra.cluster import KMedoids

url = "https://raw.githubusercontent.com/MLCourse-LU/Datasets/main/vehicles.csv"
df = pd.read_csv(filepath_or_buffer=url, header=0)

X = df.iloc[:, :-1]  # all except the last column
y = df.iloc[:, -1]  # the last column


k = 5  # try for yourself with different values

model = KMedoids(n_clusters=k)
model.fit(X)
print("centroids:\n", model.cluster_centers_, "\n")
print("labels:\n", model.labels_)


x = df["weight"]
y = df["speed"]
c = df["label"]
fig, (ax2) = plt.subplots(2, figsize=(20, 10), sharex=True, sharey=True)
ax2.scatter(x=x, y=y, c=c, s=5)
ax2.set_title("with ground truth")
ax2.set_xlabel("weight")
plt.show()
