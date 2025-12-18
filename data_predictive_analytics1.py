# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 10:32:39 2025

@author: Xiaomin Guo
"""

import pandas as pd
import os
path = "C:/Data_Predictive_Analytics/data/"
filename = 'AA2.csv'
fullpath = os.path.join(path,filename)
data_xiaomin=pd.read_csv(fullpath)

#---1. Explore the data---------
# a.Print the names of columns
print(data_xiaomin.columns.values)

# b.Print the types of columns
print(data_xiaomin.dtypes)

# c. Print unique values for each column
for col in data_xiaomin.columns:
    print(data_xiaomin[col].unique())
    
# d. Print the statistics count, min, mean, standard deviation, 1st quartile, median, 3rd quartile max of all the numeric columns(use one command).
print(data_xiaomin.describe())

# e. Print the first three records
print(data_xiaomin.head(3))

# f. Print a summary of all missing values in all columns (use one command)
print(data_xiaomin.isna().sum())

# g. Print the total number (count) of each unique value in the following categorical columns: Model, Color
print(data_xiaomin['Model'].value_counts())
print(data_xiaomin['Color'].value_counts())

#---2. Visualize the data---------
# h. Plot a histogram for the millage, use 10 bins, name the x and y axis’ appropriately, give the plot a title "firstname_millage".
import matplotlib.pyplot as plt

plt.hist(data_xiaomin['millage'], bins=10)
plt.xlabel("Millage")
plt.ylabel("Frequency")
plt.title("Xiaomin_millage")
plt.show()

# i. Plot a "scatter matrix" showing the relationship between all columns of the dataset on the diagonal of the matrix plot the kernel density function
from pandas.plotting import scatter_matrix
import matplotlib.pyplot as plt

scatter_matrix(data_xiaomin, figsize=(12, 12), diagonal='kde')
plt.suptitle("Scatter Matrix with KDE", fontsize=16)
plt.show()

# j. Create a "boxplot" for the “value” column; name the x and y axis’ appropriately, give the plot a title "firstname_box_value"
import matplotlib.pyplot as plt

plt.boxplot(data_xiaomin['value'])
plt.xlabel("Value")
plt.ylabel("Distribution")
plt.title("Xiaomin_box_value")
plt.show()

#---3. Pre-process the data ---------
# k. Remove (drop) properly the column with the most missing values. (hint: make sure you review and set the right arguments) 
data_xiaomin.dropna(axis=1, thresh=len(data_xiaomin)*0.8)

# l. Replace the missing values in the "millage" column with the median average of the column value
millage_median = data_xiaomin['millage'].median()
data_xiaomin['millage'] = data_xiaomin['millage'].fillna(millage_median)

# m. Check that there are no missing values
print(data_xiaomin.isna().sum())

# n. Convert the all the categorical columns into numeric values and drop/delete the original columns. (hint: use get dummies)  
# o. Make sure new data frame is completely numeric, name it df_firstname_numeric.
categorical_cols = data_xiaomin.select_dtypes(include=['object']).columns
print("Categorical columns:", list(categorical_cols))

# Convert categorical columns to numeric (one-hot encoding) and drop original columns
data_xiaomin_numeric = pd.get_dummies(data_xiaomin, columns=categorical_cols, drop_first=True)

# Verify all columns are now numeric
print(data_xiaomin_numeric.dtypes)

#---4. Build a model and validate ---------
# Build a predictive model, namely a tree classifier using sklearn.   
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X = data_xiaomin_numeric.drop(columns=['ConditionScore'])  
y = data_xiaomin_numeric['ConditionScore']                # target
# Name the model dt_firstname where firstname is your firstname

# Split your data 80% for training and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Use entropy for the decisions
# Maximum depth of the tree is 6
# Split the node only when you reach 12 observations per node
dt_xiaomin = DecisionTreeClassifier(
    criterion='entropy',    # use entropy
    max_depth=6,            # max depth of tree
    min_samples_split=12,   # minimum samples per node to split
    random_state=42
)

dt_xiaomin.fit(X_train, y_train)

# For validation, use 10-fold cross validation and print the mean of accuracy of the validation.

from sklearn.model_selection import StratifiedKFold, cross_val_score

min_class_count = y.value_counts().min()
cv_folds = min(10, min_class_count)

skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

cv_scores = cross_val_score(dt_xiaomin, X, y, cv=skf, scoring='accuracy')

print(f"Mean accuracy from {cv_folds}-fold CV:", cv_scores.mean())

#----5. Use the model you created using the training data to test the testing data--------
# print the accuracy of the test 
# print The confusion matrix
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# 1. Predict on the test set
y_test_pred = dt_xiaomin.predict(X_test)

# 2. Compute test accuracy
test_accuracy = accuracy_score(y_test, y_test_pred)
print("Test Accuracy:", test_accuracy)

# 3. Compute confusion matrix
cm = confusion_matrix(y_test, y_test_pred)
print("Confusion Matrix:\n", cm)

# Prune the tree: Vary the maximum depth of your predictive model from 1 to 8 
# and print the mean accuracy of the k-flod of each run on the training data.
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

# Determine the maximum allowable CV folds
min_class_count = y_train.value_counts().min()
cv_folds = min(10, min_class_count)  # cv cannot be greater than smallest class

# Vary max_depth from 1 to 8
depth_range = range(1, 9)
mean_cv_accuracies = []

for depth in depth_range:
    dt_model = DecisionTreeClassifier(
        criterion='entropy',
        max_depth=depth,
        min_samples_split=12,
        random_state=42
    )
    
    # Use StratifiedKFold to preserve class distribution
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_scores = cross_val_score(dt_model, X_train, y_train, cv=skf, scoring='accuracy')
    
    mean_cv_accuracies.append(cv_scores.mean())
    print(f"Max Depth={depth}: Mean CV Accuracy={cv_scores.mean():.4f}")
























