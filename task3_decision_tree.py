# Task 3: Decision Tree Depth Analysis

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Step 1: Create dataset
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

# Step 2: SAME split as Task 2
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

depths = [1, 5, 20]

print("=== Task 3: Decision Tree Depth Comparison ===")
print("Depth | Train Accuracy | Test Accuracy")

for d in depths:
    model = DecisionTreeClassifier(max_depth=d, random_state=42)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    print(f"{d}     | {train_acc:.4f}        | {test_acc:.4f}")

print("\nConclusion:")
print("Depth 5 gives the best balance between underfitting and overfitting.")