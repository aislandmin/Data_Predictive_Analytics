# Data Predictive Analytics Project

This repository contains two data predictive analytics tasks: one focused on predictive modeling with a decision tree classifier and the other on clustering analysis using K-means.

---

## **1. Data Predictive Analytics 1**

**Dataset:** `AA2.csv`  

### **Objective**
Write a script in Python to load the CSV file `AA2` into a Pandas data frame and perform data exploration, visualization, preprocessing, model building, validation, and analysis.

### **Data Exploration**
1. Print the names of columns.  
2. Print the types of columns.  
3. Print the unique values in each column.  
4. Print the statistics (count, min, mean, standard deviation, 1st quartile, median, 3rd quartile, max) of all numeric columns.  
5. Print the first three records.  
6. Print a summary of all missing values in all columns.  
7. Print the total count of each unique value in the categorical columns: `Model` and `Color`.

### **Data Visualization**
1. Plot a histogram for the `millage` column with 10 bins. Name the axes appropriately and title it `"firstname_millage"`.  
2. Plot a scatter matrix showing relationships between all columns; use kernel density function on the diagonal.  
3. Create a boxplot for the `value` column with appropriate axes and title `"firstname_box_value"`.

### **Data Preprocessing**
1. Remove (drop) the column with the most missing values.  
2. Replace missing values in the `millage` column with its median value.  
3. Verify that there are no missing values.  
4. Convert all categorical columns into numeric values and drop the original columns.  
5. Ensure the resulting data frame is completely numeric, named `df_firstname_numeric`.

### **Model Building and Validation**
1. Build a decision tree classifier named `dt_firstname`.  
2. Split the data into 80% training and 20% testing.  
3. Use entropy as the decision criterion.  
4. Set maximum depth to 6.  
5. Split nodes only when there are at least 12 observations.  
6. Perform 10-fold cross-validation and report the mean accuracy.

### **Model Testing**
1. Test the model on the testing data.  
2. Report the accuracy of the test.  
3. Print the confusion matrix.  
4. Prune the tree by varying maximum depth from 1 to 8 and report mean accuracy for each depth.

### **Analysis**
**Key Highlights:**  
- Dataset contains 15 columns, including numeric features such as `millage`, `value`, `Year`, `EngineSize`, `Doors`, `Weight`, `HP`, `Torque`, `OwnerCount`, and target `ConditionScore`.  
- Categorical features include `Model`, `Color`, `FuelType`, `Transmission`, and `SellerType`.  
- Only `millage` has missing values (4 out of 19 rows, ~21%).  
- Dataset is very small, limiting the ability to build highly accurate predictive models.

**Tree Pruning Recommendation:**  
- Mean cross-validation accuracy remained constant (0.3333) when varying depth from 1 to 8.  
- A maximum depth of 1 is recommended to avoid overfitting and maintain simplicity.  

**Confusion Matrix Findings:**  
- Few true positives for `ConditionScore` classes 6 and 9; most classes misclassified.  
- Overall test accuracy is low (0.25).  
- Precision and recall are very low for most classes.  
- Model underfits due to small dataset and limited samples per class.

---

## **2. Data Predictive Analytics 2**

**Dataset:** `Missisagua_dealer.txt`  

### **Objective**
Write a script in Python to load the TXT file into a Pandas data frame, perform data exploration, preprocessing, standardization, K-means clustering, and analysis.

### **Data Exploration**
1. Print the names of columns.  
2. Print the types of columns.  
3. Print the statistics (count, min, mean, standard deviation, 1st quartile, median, 3rd quartile, max) of all numeric columns.  
4. Print the first three records.  
5. Print a summary of all missing values in all columns.

### **Data Preprocessing**
1. Convert all categorical columns into numeric values and drop the original columns.  
2. Verify that there are no missing values.  
3. Save the new numeric dataset as `df2_firstname_numeric`.  
4. Standardize the dataset.  
5. Print the statistics (count, min, mean, standard deviation, 1st quartile, median, 3rd quartile, max) of all numeric columns.  
6. Save the standardized dataset as `df2_firstname_standardized`.

### **Model Building**
1. Cluster the data into 5 clusters using K-means. Add a column `cluster_firstname` reflecting the cluster number.  
2. Plot a histogram of the clusters titled `"firstname_clusters"`.  
3. Print the number of observations in each cluster.

### **Analysis**
**Cluster Observations:**  
- Cluster 0: 21 observations  
- Cluster 1: 22 observations  
- Cluster 2: 22 observations  
- Cluster 3: 16 observations  
- Cluster 4: 26 observations  

**Cluster Evaluation:**  
- Clusters are fairly evenly distributed, indicating natural separation of data into multiple groups.  
- Standardization ensures no single feature disproportionately influences clustering.  
- Choice of five clusters appears reasonable; further validation (elbow method, silhouette score) is recommended for confirming optimal cluster number.

---

**The End**
