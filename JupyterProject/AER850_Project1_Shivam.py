#%% md
# # AER850 PROJECT 1: Augmented Reality
# 
# 
#%% md
# ### **STEP 1**
# Read data from a csv file and convert that into a dataframe, which will allow for all further analysis and data manipulation.
# 
# 
# Package(s) required: Pandas
# 
#%%
# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.metrics import (
    f1_score,
    recall_score,
    precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import joblib
#%%
# Open and read data from a csv file
df = pd.read_csv(r"C:\Users\shiva\OneDrive\Desktop\AER850\AER850_Project1_ShivamPathak\JupyterProject\Project 1 Data.csv")
df.head()
#%%
# Print data info
print(df.info)
#%% md
# ### **STEP 2**
# Perform statistical analysis on the dataset and visualize the dataset behaviour within each
# class. This will provide an initial understanding of the raw data behaviour. You are required
# to include the plots and explain the findings.
# 
# 
# Package(s) required: Matplotlib, Pandas, Numpy
#%%
df.describe() # describe behaviour of raw data
#%%
# Create histograms of each column in dataset
df.hist(bins=10, figsize=(12, 10), edgecolor='black', grid=False)
plt.tight_layout()
plt.show()
#%%
# matplotlib 3D plotter

# Create a 3D Scatter Plot with step as a colour scheme
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Convert Step to categorical color codes
colors = pd.Categorical(df['Step']).codes

sc = ax.scatter(df['X'], df['Y'], df['Z'], c=colors, cmap='viridis', marker='o')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
fig.colorbar(sc, ax=ax, label='Step')

plt.title('Columns XYZ & Step 3D Scatter Plot: Colored by Step')
plt.show()

#%% md
# ### **STEP 3**
# Assess the correlation of the features with the target variable. A correlation study provides
# an understanding of how the features impact the target variable. A common correlation
# method used is Pearson Correlation. You are required to include the correlation plot, and
# explain the correlation between the features and the target variables, along with the impact
# it could have on your predictions.
# 
# 
# Package(s) required: Seaborn, Pandas
#%%
# Check for missing values in entire DataFrame (True if missing values exist)
has_missing = df.isnull().values.any()

# Count total number of missing values in the DataFrame
total_missing = df.isnull().sum().sum()

print(f"Any missing data? {has_missing}")
print(f"Total missing values: {total_missing}")
#%% md
# No data missing in df. Good to continue correlation.
#%%
# Correlation matrix and represent it in a heatmap
correlation_matrix = df.corr()
print(correlation_matrix)
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, center=0)
plt.title('Correlation Heatmap')
plt.show()
#%% md
# ### **STEP 4**
# Prepare the data to create three classification models (based on ML algorithms). The dataset
# needs to be split into training and testing categories to develop the models. For each ML
# model, utilize grid search cross-validation to assess the hyperparameters that give you the
# best results. You are required to explain your selected choice of classification algorithms.
# In addition to the three classification models with grid search cross-validation, you must
# make one model based on using RandomizedSearchCV. This will provide another method of determining the best hyperparameters to optimize your results.
# 
# 
# Package(s) required: scikit-learn - All ML models can be accessed from the sklearn package
#%%
# Splitting dataframe into training and testing with 20% test size. Followed by scaling the split.

X = df[['X', 'Y', 'Z']]  # Features
y = df['Step']           # Target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the feature data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
#%%
# Logistic Regressor Classifier

# Create the model
lrc = LogisticRegression(random_state=42)

# Hyperparameter grid
hyperparams = {
    'C': [0.1, 1, 10, 100],
    'max_iter': [200, 500]
}

# Setup GridSearchCV
gs = GridSearchCV(
    estimator=lrc,
    param_grid=hyperparams,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

# Fit grid search to training data
gs.fit(X_train_scaled, y_train)

# Extract the best estimator and parameters
print(f"Best parameters: {gs.best_params_}")
print(f"Best Logistic Regression model: {gs.best_estimator_}")
print(f"Best cross-validated score: {gs.best_score_:.4f}")

# Make predictions using best model from grid search
y_pred = gs.best_estimator_.predict(X_test_scaled)

# Display first five rows of actual and predicted values
comparison = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})
print(comparison.head())
#%%
# Decision Tree Classifier
dtc = DecisionTreeClassifier(random_state=42)
param_grid_dt = {
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10]
}

# Set up GridSearchCV
grid_search_dt = GridSearchCV(dtc, param_grid_dt, cv=5, scoring='accuracy', n_jobs=-1)
grid_search_dt.fit(X_train_scaled, y_train)

print("Best Decision Tree model:", grid_search_dt.best_estimator_)
#%%
# Random Forest Classifier
rf = RandomForestClassifier(random_state=42)
param_grid_rf = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10]
}

grid_search_rf = GridSearchCV(rf, param_grid_rf, cv=5, scoring='accuracy', n_jobs=-1)
grid_search_rf.fit(X_train_scaled, y_train)
print("Best Random Forest Model:", grid_search_rf.best_estimator_)
print("Best cross-validated accuracy:", grid_search_rf.best_score_)
#%%
# K-NearestNeighbour Classifier with RandomizedSearchCV
knn = KNeighborsClassifier()

param_dist_knn = {
    'n_neighbors': np.arange(1, 51),                 # 1 to 50 neighbors
    'weights': ['uniform', 'distance'],
    'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute'],
    'leaf_size': np.arange(10, 51)                   # 10 to 50
}

random_search_knn = RandomizedSearchCV(
    estimator=knn,
    param_distributions=param_dist_knn,
    n_iter=60,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    random_state=24
)

random_search_knn.fit(X_train_scaled, y_train)
best_knn_model = random_search_knn.best_estimator_
print(f"Best KNN Model from RandomizedSearchCV: {best_knn_model}")
#%% md
# ### **STEP 5**
# Compare the overall performance of each model based on f1 score, precision and accuracy.
# You are required to provide an explanation to what these metrics mean and which metric
# to prioritize for this use-case. Based on the selected model, create a confusion matrix to
# visualize the performance of your model. Include the confusion matrix in the report as well.
# 
# 
# Package(s) required: scikit-learn (Metrics, Confusion Matrix)
#%%
# Performance of the Logistic Regression Model
# Predict on test data
y_pred = gs.predict(X_test_scaled)  # Replace lrc_model with your logistic regression model variable
# Calculate metrics
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title('Logistic Regression Confusion Matrix')
plt.show()
#%%
# Performance of Decision Tree Classifier
# Make predictions on the test set
y_pred_dt = grid_search_dt.best_estimator_.predict(X_test_scaled)

# Generate classification report as dataframe
report_dict_dt = classification_report(y_test, y_pred_dt, output_dict=True)
report_df_dt = pd.DataFrame(report_dict_dt).transpose().round(2)

print(report_df_dt)  # Tabular summary for precision, recall, f1-score, support

# Confusion matrix
cm_dt = confusion_matrix(y_test, y_pred_dt)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_dt)
disp.plot(cmap=plt.cm.Blues)
plt.title('Decision Tree Confusion Matrix')
plt.show()
#%%
# Performance of Random Forest Classifier
y_pred_rf = grid_search_rf.best_estimator_.predict(X_test_scaled)

# Classification report as DataFrame
report_dict_rf = classification_report(y_test, y_pred_rf, output_dict=True)
report_df_rf = pd.DataFrame(report_dict_rf).transpose().round(2)
print(report_df_rf)

# Confusion matrix plot
cm_rf = confusion_matrix(y_test, y_pred_rf)
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf)
disp_rf.plot(cmap=plt.cm.Blues)
plt.title('Random Forest Confusion Matrix')
plt.show()
#%%
# Performance of KNN Classifier with RandomizedSearch
y_pred_knn = best_knn_model.predict(X_test_scaled)

# Classification report as DataFrame
report_dict_knn = classification_report(y_test, y_pred_knn, output_dict=True)
report_df_knn = pd.DataFrame(report_dict_knn).transpose().round(2)
print(report_df_knn)

# Confusion matrix
cm_knn = confusion_matrix(y_test, y_pred_knn)
disp_knn = ConfusionMatrixDisplay(confusion_matrix=cm_knn)
disp_knn.plot(cmap=plt.cm.Blues)
plt.title('KNN Confusion Matrix')
plt.show()
#%% md
# ### **STEP 6**
# Using scikit-learn’s StackingClassifier, combine two of the previously trained models to analyze the impact of model stacking on overall performance. Evaluate the performance of
# the stacked model based on their f1 score, precision and accuracy along with a confusion
# matrix to provide a clear visual representation. Include this confusion matrix in the report
# for detailed performance analysis. If a significant increase in accuracy is observed, discuss
# how combining complementary strengths of the models contributed to the improvement.
# Conversely, if the change is minimal, explain why you think the stacking models had limited
# effectiveness.
# 
# 
# Package(s) required: scikit-learn
#%%
# StackingClassifier to combine KNN and Random Forest Classifiers
# Define base estimators (KNN and Random Forest)
base_estimators = [
    ('knn', best_knn_model),  # Your best KNN model from RandomizedSearchCV
    ('rf', grid_search_rf.best_estimator_)  # Your best Random Forest model from GridSearchCV
]
# Define the stacking classifier with Logistic Regression as meta-learner
stacking_clf = StackingClassifier(
    estimators=base_estimators,
    final_estimator=LogisticRegression(random_state=42),
    n_jobs=-1
)

# Fit the stacking classifier
stacking_clf.fit(X_train_scaled, y_train)

# Predict on the test set
y_pred_stack = stacking_clf.predict(X_test_scaled)

# Classification report as DataFrame with 2 decimal places
report_dict_stack = classification_report(y_test, y_pred_stack, output_dict=True)
report_df_stack = pd.DataFrame(report_dict_stack).transpose().round(2)

print("Stacked Model (KNN + Random Forest) Classification Report:")
print(report_df_stack)

# Confusion matrix for stacked model
cm_stack = confusion_matrix(y_test, y_pred_stack)
disp_stack = ConfusionMatrixDisplay(confusion_matrix=cm_stack)
disp_stack.plot(cmap=plt.cm.Blues)
plt.title('Stacked Model (KNN + Random Forest) Confusion Matrix')
plt.show()
#%% md
# ### **STEP 7**
# Package the selected model and save it in a joblib format, this allows you to call the model
# to predict the class based on random set of coordinates given.
# 
# 
# Package(s) required: Joblib
#%% md
# Based on the data set provide, you are required to predict the corresponding maintenance step: [9.375,3.0625,1.51], [6.995,5.125,0.3875], [0,3.0625,1.93], [9.4,3,1.8], [9.4,3,1.3]
#%%
# Load the saved model and scaler
rf_model = joblib.load('best_random_forest_model.joblib')
scaler = joblib.load('scaler.joblib')

# Define feature column names
feature_names = ['X','Y','Z']

# Input samples (maintenance step data)
samples = np.array([
    [9.375, 3.0625, 1.51],
    [6.995, 5.125, 0.3875],
    [0, 3.0625, 1.93],
    [9.4, 3, 1.8],
    [9.4, 3, 1.3]
])

# Convert input to DataFrame with correct column names
samples_df = pd.DataFrame(samples, columns=feature_names)

# Scale input samples
samples_scaled = scaler.transform(samples_df)

# Predict maintenance steps
predicted_steps = rf_model.predict(samples_scaled)
print(f"Predicted maintenance steps: {predicted_steps}")

# Print each prediction with its corresponding input
print(f"Sample 1: {samples[0]} → Predicted maintenance step: {predicted_steps[0]}")
print(f"Sample 2: {samples[1]} → Predicted maintenance step: {predicted_steps[1]}")
print(f"Sample 3: {samples[2]} → Predicted maintenance step: {predicted_steps[2]}")
print(f"Sample 4: {samples[3]} → Predicted maintenance step: {predicted_steps[3]}")
print(f"Sample 5: {samples[4]} → Predicted maintenance step: {predicted_steps[4]}")

# Create an interactive 3D plot for aesthetic representation of step predictions
import plotly.graph_objs as go

fig = go.Figure(data=[go.Scatter3d(
    x=samples[:, 0],  # X coordinates
    y=samples[:, 1],  # Y coordinates
    z=samples[:, 2],  # Z coordinates
    mode='markers+text',
    marker=dict(
        size=15,
        color=predicted_steps,
        colorscale='Viridis',
        opacity=0.8,
        colorbar=dict(title="Maintenance Step")
    ),
    text=[f"Step {p}" for p in predicted_steps],
    textfont=dict(color="white", size=12),
    textposition='top center'
)])

fig.update_layout(
    scene=dict(
        xaxis=dict(
            title=dict(text='X', font=dict(color='white')),
            tickfont=dict(color='white'),
            gridcolor='gray',
            zerolinecolor='gray',
            backgroundcolor='black'
        ),
        yaxis=dict(
            title=dict(text='Y', font=dict(color='white')),
            tickfont=dict(color='white'),
            gridcolor='gray',
            zerolinecolor='gray',
            backgroundcolor='black'
        ),
        zaxis=dict(
            title=dict(text='Z', font=dict(color='white')),
            tickfont=dict(color='white'),
            gridcolor='gray',
            zerolinecolor='gray',
            backgroundcolor='black'
        ),
        bgcolor='black'
    ),
    paper_bgcolor='black',
    title=dict(
        text='Interactive 3D Maintenance Step Predictions',
        font=dict(color='white', size=20)
    ),
    font=dict(color='white')
)
fig.show()