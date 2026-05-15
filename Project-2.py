#!/usr/bin/env python
# coding: utf-8

# In[1]:


from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load the digits dataset
data = load_digits()
X = data.data
y = data.target

# Scale the features for better accuracy in KNN
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Hyperparameter tuning for KNN
param_grid = {'n_neighbors': range(1, 21), 'weights': ['uniform', 'distance']}
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

# Get the best model and its parameters
best_knn = grid_search.best_estimator_
print("Best Parameters:", grid_search.best_params_)

# Predict the target values for the test set
y_pred = best_knn.predict(X_test)

# Calculate classification metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# Confusion matrix for more insight
conf_matrix = confusion_matrix(y_test, y_pred)
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Greens")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Confusion Matrix")
plt.show()

# Plot accuracy for each value of n_neighbors
results = grid_search.cv_results_
n_neighbors = param_grid['n_neighbors']
accuracies = [results['mean_test_score'][i] for i in range(len(results['mean_test_score'])) if results['param_weights'][i] == 'uniform']

plt.figure(figsize=(10, 6))
plt.plot(n_neighbors, accuracies, marker='o', linestyle='-', color='g')
plt.xlabel("Number of Neighbors (n_neighbors)")
plt.ylabel("Cross-Validated Accuracy")
plt.title("Accuracy for Different n_neighbors in KNN")
plt.grid()
plt.show()


# In[ ]:




