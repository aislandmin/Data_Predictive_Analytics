# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 10:32:39 2025

@author: Xiaomin Guo
"""

import pandas as pd
import os
path = "C:/Data_Predictive_Analytics/data/"
filename = 'Misissagua_dealer.txt'
fullpath = os.path.join(path,filename)
data_xiaomin=pd.read_csv(fullpath, sep='	')

#---1.Explore the data-----------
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

#---2.Preprocess the data-----------
# Convert the all the categorical columns into numeric values and drop/delete the original columns. (hint: use get dummies)  
# Make sure new data frame is completely numeric, name it df_firstname_numeric.
categorical_cols = data_xiaomin.select_dtypes(include=['object']).columns
print("Categorical columns:", list(categorical_cols))

# Convert categorical columns to numeric (one-hot encoding) and drop original columns
df2_xiaomin_numeric = pd.get_dummies(data_xiaomin, columns=categorical_cols, drop_first=True)

# Convert all boolean columns to int
bool_cols = df2_xiaomin_numeric.select_dtypes(include=['bool']).columns
df2_xiaomin_numeric[bool_cols] = df2_xiaomin_numeric[bool_cols].astype(int)

# Verify all columns are now numeric
print(df2_xiaomin_numeric.dtypes)

# Standardize df2_xiaomin_numeric (hint: use preprocessing)
from sklearn.preprocessing import StandardScaler

# Initialize the scaler
scaler = StandardScaler()

# Fit and transform the numeric DataFrame
df2_xiaomin_standardized = scaler.fit_transform(df2_xiaomin_numeric)

# Convert back to DataFrame to keep column names
df2_xiaomin_standardized = pd.DataFrame(df2_xiaomin_standardized, columns=df2_xiaomin_numeric.columns)

# Verify
print(df2_xiaomin_standardized.head())

#Print the statistics count, min, mean, standard deviation, 1st quartile, 
# median, 3rd quartile max of all the numeric columns(use one command)
xiaomin_missisagua_dealer = df2_xiaomin_standardized.describe()
print(xiaomin_missisagua_dealer.round(3))

#---3.Build a model-----------
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# 3.1 Cluster the data into 5 clusters using KMeans
kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(df2_xiaomin_standardized)

# Add cluster labels to the DataFrame
df2_xiaomin_standardized['cluster_xiaomin'] = clusters

# 3.2 Plot a histogram of the clusters
plt.figure(figsize=(8,5))
plt.hist(df2_xiaomin_standardized['cluster_xiaomin'], bins=range(6), align='left', rwidth=0.8, color='skyblue')
plt.xlabel('Cluster Number')
plt.ylabel('Number of Observations')
plt.title('xiaomin_clusters')
plt.xticks(range(5))
plt.show()

# 3.3 Print the number of observations in each cluster
print("Number of observations in each cluster:")
print(df2_xiaomin_standardized['cluster_xiaomin'].value_counts().sort_index())
















