import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from knn import KNN


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    class_names = iris.target_names

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=6, stratify=y)
   
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Number of classes: {len(class_names)}")

    knn = KNN(k=5, distance_metric="euclidean", weights="uniform")
    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

  
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

   
    proba = knn.predict_proba(X_test[:5])
    for i, p in enumerate(proba):
        print(f"Sample {i+1}: class0={p[0]:.2f}, class1={p[1]:.2f}, class2={p[2]:.2f}")


    k_values = [1, 3, 5, 7, 9, 11, 15, 20]
    for k in k_values:
        knn = KNN(k=k)
        knn.fit(X_train, y_train)
        acc = accuracy_score(y_test, knn.predict(X_test))
        print(f"k = {k:2d} -> Accuracy: {acc:.2%}")

   
    from sklearn.neighbors import KNeighborsClassifier
    sk_knn = KNeighborsClassifier(n_neighbors=5)
    sk_knn.fit(X_train, y_train)
    sk_pred = sk_knn.predict(X_test)
    sk_acc = accuracy_score(y_test, sk_pred)
    print(f"Scikit-learn KNN accuracy: {sk_acc:.2%}")
    print(f"Our KNN accuracy: {accuracy_score(y_test, y_pred):.2%}")


if __name__ == "__main__":
    main()