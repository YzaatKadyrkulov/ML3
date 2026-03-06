import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Этап 1. Загрузка данных
data = pd.read_csv("tested.csv")

data = data.drop(['Name','Ticket','Cabin'], axis=1)
data = data.dropna()

X = data.drop("Survived", axis=1)
y = data["Survived"]

X = pd.get_dummies(X)

# train / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Этап 2. Обучение моделей
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

tree_model = DecisionTreeClassifier()
tree_model.fit(X_train, y_train)

# проверка переобучения
train_acc = log_model.score(X_train, y_train)
test_acc = log_model.score(X_test, y_test)

print("Train Accuracy:", train_acc)
print("Test Accuracy:", test_acc)

# Предсказание
log_pred = log_model.predict(X_test)
tree_pred = tree_model.predict(X_test)

# Этап 3. Оценка качества
log_accuracy = accuracy_score(y_test, log_pred)
tree_accuracy = accuracy_score(y_test, tree_pred)

print("Logistic Regression Accuracy:", log_accuracy)
print("Decision Tree Accuracy:", tree_accuracy)

if log_accuracy > tree_accuracy:
    print("Лучше работает: Logistic Regression")
elif tree_accuracy > log_accuracy:
    print("Лучше работает: Decision Tree")
else:
    print("Обе модели работают одинаково")

log_matrix = confusion_matrix(y_test, log_pred)
tree_matrix = confusion_matrix(y_test, tree_pred)

print("Logistic Regression Confusion Matrix:\n", log_matrix)
print("Decision Tree Confusion Matrix:\n", tree_matrix)

# Этап 5. Визуализация (матрица ошибок)

plt.figure()
sns.heatmap(log_matrix, annot=True, fmt="d")
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

plt.figure()
sns.heatmap(tree_matrix, annot=True, fmt="d")
plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
