# -*- coding: utf-8 -*-
"""
Created on Sun Apr 13 02:47:16 2025

@author: Jasper Zhou
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from mlxtend.feature_selection import SequentialFeatureSelector as SFS

# ------------------ LOAD & FEATURE ENGINEERING ------------------
df = pd.read_csv("avocado.csv")
df.dropna(inplace=True)
df.drop(columns=['Unnamed: 0'], inplace=True)
df['Date'] = pd.to_datetime(df['Date'])
df['year'] = df['Date'].dt.year
df['month'] = df['Date'].dt.month
df['week_of_year'] = df['Date'].dt.isocalendar().week

# Season label
def get_season(month):
    if month in [12, 1, 2]: return 'Winter'
    elif month in [3, 4, 5]: return 'Spring'
    elif month in [6, 7, 8]: return 'Summer'
    else: return 'Fall'
df['season'] = df['month'].apply(get_season)

# Region-level average price and volume
region_avg = df.groupby('region')[['AveragePrice', 'Total Volume']].mean().reset_index()
region_avg.columns = ['region', 'region_avg_price', 'region_avg_volume']
df = df.merge(region_avg, on='region', how='left')

# ------------------ OLS LINEAR REGRESSION ------------------
df_ols = df.copy()
df_ols.drop(columns=['4046', '4225', '4770', 'Total Bags', 'region', 'Date'], inplace=True)
df_ols = pd.get_dummies(df_ols, columns=['type', 'season'], drop_first=True)
df_ols = df_ols.apply(pd.to_numeric, errors='coerce')
df_ols.dropna(inplace=True)

X_ols = df_ols[['year', 'Small Bags', 'Large Bags', 'XLarge Bags', 'type_organic',
                'region_avg_price', 'region_avg_volume',
                'season_Spring', 'season_Summer', 'season_Winter']].astype(float)
y_ols = df_ols['Total Volume'].astype(float)
X_ols = sm.add_constant(X_ols)
ols_model = sm.OLS(y_ols, X_ols).fit()

print("========== OLS Linear Regression ==========")
print(ols_model.summary())

# ------------------ LOGISTIC REGRESSION with SFS ------------------
df_log = df.copy()
df_log['high_volume'] = (df_log['Total Volume'] > 10000).astype(int)
df_log = pd.get_dummies(df_log, columns=['type', 'season'], drop_first=True)

X_log = df_log[['year', 'Small Bags', 'Large Bags', 'XLarge Bags', 'Total Bags','AveragePrice', 'type_organic','week_of_year']]
y_log = df_log['high_volume']
X_train_log, X_test_log, y_train_log, y_test_log = train_test_split(X_log, y_log, test_size=0.3, stratify=y_log, random_state=42)

base_lr = LogisticRegression(solver='liblinear', max_iter=1000)
base_lr.fit(X_train_log,y_train_log)
y_pred = base_lr.predict(X_test_log)
print("\n========== Logistic Regression ==========")
print(classification_report(y_test_log, y_pred))
sfs = SFS(base_lr,
          k_features='best',
          forward=True,
          floating=False,
          scoring='f1',
          cv=5,
          n_jobs=-1)
sfs = sfs.fit(X_train_log, y_train_log)

X_train_sfs = sfs.transform(X_train_log)
X_test_sfs = sfs.transform(X_test_log)

logreg_final = LogisticRegressionCV(cv=5, scoring='f1', penalty='l2', max_iter=1000)
logreg_final.fit(X_train_sfs, y_train_log)
y_pred_final = logreg_final.predict(X_test_sfs)

print("\n========== Logistic Regression with SFS ==========")
print("Selected features:", list(sfs.k_feature_names_))
print(classification_report(y_test_log, y_pred_final))



# ------------------ RANDOM FOREST with GridSearchCV ------------------
df_rf = df.copy()
df_rf['above_avg_price'] = (df_rf['AveragePrice'] > df_rf.groupby('Date')['AveragePrice'].transform('mean')).astype(int)
df_rf = pd.get_dummies(df_rf, columns=['type', 'season'], drop_first=True)

X_rf = df_rf.drop(columns=['Date', 'AveragePrice', 'Total Volume', 'region', 'above_avg_price'], errors='ignore')
y_rf = df_rf['above_avg_price']
X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(X_rf, y_rf, test_size=0.3, stratify=y_rf, random_state=42)

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [4, 6, 8],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2']
}
rf = RandomForestClassifier(random_state=42)
grid_search_rf = GridSearchCV(rf, param_grid, scoring='f1', cv=3, n_jobs=-1)
grid_search_rf.fit(X_train_rf, y_train_rf)
best_rf = grid_search_rf.best_estimator_
y_pred_rf = best_rf.predict(X_test_rf)

print("\n========== Random Forest with GridSearchCV ==========")
print("Best Parameters:", grid_search_rf.best_params_)
print(classification_report(y_test_rf, y_pred_rf))


# ------------------ KMEANS CLUSTERING ------------------

from sklearn.cluster import KMeans

# Create a copy for clustering
df_km = df.copy()
df_km['type_organic'] = (df_km['type'] == 'organic').astype(int)

# Select features for clustering
features = ['AveragePrice', 'Total Volume', 'Small Bags', 'Large Bags', 'XLarge Bags']
X_km = df_km[features]

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_km)

# ----------- Elbow Method to Determine Optimal K -----------
inertia = []
k_range = range(1, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia, marker='o')
plt.title("Elbow Method for Optimal k")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia (Within-Cluster Sum of Squares)")
plt.xticks(k_range)
plt.grid(True)
plt.tight_layout()
plt.show()

# ----------- Apply KMeans with Optimal K (let’s use k=2) -----------
kmeans = KMeans(n_clusters=2, random_state=42)
df_km['cluster'] = kmeans.fit_predict(X_scaled)

# ----------- Scatter Plot: Average Price vs Total Volume by Cluster -----------
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df_km, x='AveragePrice', y='Total Volume', hue='cluster', palette='Set2', alpha=0.7)
plt.title('KMeans Clustering: Price vs Volume')
plt.xlabel('Average Price')
plt.ylabel('Total Volume')
plt.tight_layout()
plt.show()

# ----------- Type Distribution by Cluster -----------
type_cluster = df_km.groupby(['cluster', 'type_organic']).size().unstack(fill_value=0)
type_cluster_pct = type_cluster.div(type_cluster.sum(axis=1), axis=0)

type_cluster_pct.plot(kind='bar', stacked=True, figsize=(8,5))
plt.title('Avocado Type Distribution per Cluster')
plt.xlabel('Cluster')
plt.ylabel('Proportion')
plt.xticks(rotation=0)
plt.legend(['Conventional (0)', 'Organic (1)'], title='Type')
plt.tight_layout()
plt.show()

# ---------------Chart Exhibition------------------
# check Top 10 regions Total Volume and AveragePrice
pd.set_option('display.float_format', '{:,.2f}'.format)

df.groupby('region')['Total Volume'].mean()
df.groupby('region')['AveragePrice'].mean()

df.groupby('region')['Total Volume'].mean().sort_values(ascending=False).head(10)
df.groupby('region')['AveragePrice'].mean().sort_values(ascending=False).head(10)



# visualization

# Plot 1: Distribution of AveragePrice (the average price of a single avocado)
plt.figure(figsize=(8, 5))
sns.histplot(df["AveragePrice"], bins=30, kde=True)
plt.title("Distribution of Avocado Prices")
plt.xlabel("Average Price")
plt.ylabel("Frequency")
plt.show()


# Plot 2: Distribution of AveragePrice by Type
plt.figure(figsize=(10, 6))
sns.histplot(data=df[df["type"] == "conventional"], x="AveragePrice", bins=30, kde=True, stat="density", element="step", label="Conventional")
sns.histplot(data=df[df["type"] == "organic"], x="AveragePrice", bins=30, kde=True, stat="density", element="step", label="Organic")
plt.title("Distribution of Avocado Prices by Type")
plt.xlabel("Average Price")
plt.ylabel("Density")
plt.legend(title="Avocado Type")
plt.show()


# Plot 3: Price over time
plt.figure(figsize=(14, 5))
sns.lineplot(data=df.sort_values("Date"), x="Date", y="AveragePrice", hue="type")
plt.title("Avocado Prices Over Time by Type")
plt.ylabel("Average Price")
plt.xlabel("Date")
plt.show()


# Plot 4: Heatmap of numeric correlations
plt.figure(figsize=(10, 8))
sns.heatmap(df.select_dtypes(include='number').corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()


# Plot 5: Group by region and get all Total Volume values (one point per row per region)
region_volume = df[["region", "Total Volume"]]
# Plot scatter plot: x-axis = region, y-axis = Total Volume (jitter to avoid overlap)
plt.figure(figsize=(16, 6))
sns.stripplot(data=region_volume, x="region", y="Total Volume", jitter=True, size=3, alpha=0.5)
plt.xticks(rotation=90)
plt.title("Scatter Plot of Total Volume by Region")
plt.xlabel("Region")
plt.ylabel("Total Volume")
plt.ylim(0, df["Total Volume"].quantile(0.99))  # Trim extreme outliers for clarity
plt.show()


# Plot 6: Boxplot for selected regions
# Filter for selected regions
selected_regions = ["West", "SouthCentral", "Northeast", "Southeast", "Midsouth"]
filtered_df = df[df["region"].isin(selected_regions)]

plt.figure(figsize=(10, 6))
sns.boxplot(data=filtered_df, x="region", y="Total Volume")
plt.title("Boxplot of Total Volume for Selected Regions")
plt.xlabel("Region")
plt.ylabel("Total Volume")
plt.ylim(0, filtered_df["Total Volume"].quantile(0.99))  # Remove extreme outliers for better view
plt.show()
