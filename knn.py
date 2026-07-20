import numpy as np
from collections import Counter

class KNN:
    def __init__(self, k=5, distance_metric="euclidean", p=2, weights="uniform"):
        self.k = k
        self.distance_metric = distance_metric
        self.p = p
        self.weights = weights
        self.X_train = None
        self.y_train = None
        self.n_classes = None

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        self.n_classes = len(np.unique(y))
        return self

    def _compute_distances(self, x):
        if self.distance_metric == "euclidean":
            return np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        elif self.distance_metric == "manhattan":
            return np.sum(np.abs(self.X_train - x), axis=1)
        elif self.distance_metric == "minkowski":
            return np.sum(np.abs(self.X_train - x) ** self.p, axis=1) ** (1 / self.p)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")

    def _predict_single(self, x):
        distances = self._compute_distances(x)
        k_indices = np.argsort(distances)[:self.k]
        k_labels = self.y_train[k_indices]

        if self.weights == "uniform":
            most_common = Counter(k_labels).most_common(1)[0][0]
            return most_common
        else:  
            k_distances = distances[k_indices]
            k_distances = np.where(k_distances == 0, 1e-10, k_distances)
            weights = 1.0 / k_distances

            weighted_votes = {}
            for label, weight in zip(k_labels, weights):
                weighted_votes[label] = weighted_votes.get(label, 0) + weight
            return max(weighted_votes, key=weighted_votes.get)

    def predict(self, X):
        X = np.array(X)
        return np.array([self._predict_single(x) for x in X])

    def _predict_proba_single(self, x):
        distances = self._compute_distances(x)
        k_indices = np.argsort(distances)[:self.k]
        k_labels = self.y_train[k_indices]

        proba = np.zeros(self.n_classes)
        for label in k_labels:
            proba[label] += 1

        proba = proba / self.k
        return proba

    def predict_proba(self, X):
        X = np.array(X)
        return np.array([self._predict_proba_single(x) for x in X])