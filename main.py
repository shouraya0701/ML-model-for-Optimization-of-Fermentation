import pandas as pd
import io
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


csv_data = """Run order,Temperature (°C),Time (h),pH,Methanol conc (g/L),Glucose conc (g/L),Observed citric acid yield (g/L),Predicted citric acid yield (g/L),Residuals (g/L)
1,25,10,5,24,3,12.33,12.30,0.03
2,30,40,6,60,4,11.77,11.73,0.04
3,30,40,3,60,7,12.20,11.77,0.43
4,30,110,3,60,4,10.36,10.19,0.17
5,30,30,3,60,4,10.28,10.21,0.07
6,40,40,3,60,4,13.18,11.91,1.27
7,25,80,2,96,6,12.97,12.71,0.26
8,25,10,2,96,3,13.28,13.50,-0.22
9,25,10,2,24,6,10.31,10.40,-0.10
10,35,80,5,96,6,10.23,9.73,0.50
11,25,80,5,24,6,12.38,12.31,0.07
12,30,40,0,60,4,12.10,12.12,-0.02
13,35,80,2,24,6,11.20,11.35,-0.15
14,25,80,2,24,3,14.29,14.05,0.25
15,30,40,3,60,1,12.66,12.42,0.24
16,35,10,2,24,3,11.69,11.77,-0.08
17,30,40,3,72,4,15.51,15.54,-0.03
18,35,80,2,96,3,12.74,12.87,-0.13
19,25,10,5,96,6,10.08,11.74,-1.67
20,20,40,3,60,4,10.26,10.55,-0.29
21,35,10,5,96,3,10.36,10.12,0.24
22,30,40,3,12,4,11.13,10.87,0.26
23,35,10,2,96,6,10.92,11.11,-0.18
24,30,40,3,60,4,10.46,11.08,-0.62
25,25,80,5,96,3,10.33,10.44,-0.11
26,35,10,5,24,6,13.02,13.06,-0.04
27,35,80,5,24,3,10.49,10.67,-0.18
"""

df = pd.read_csv(io.StringIO(csv_data))

df.columns = df.columns.str.replace('\n', ' ').str.strip()

print(df.head())

df_ml = df.drop(["Predicted citric acid yield (g/L)", "Residuals (g/L)", "Run order"],axis=1)

X = df_ml.drop("Observed citric acid yield (g/L)", axis=1)
y = df_ml["Observed citric acid yield (g/L)"]

plt.scatter(X["Temperature (°C)"], y)
plt.xlabel("Temperature (°C)")
plt.ylabel("Citric acid yield (g/L)")
plt.title("Temperature vs Citric Acid Yield")
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(df_ml.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.show()

from sklearn.preprocessing import MinMaxScaler
# Scaling
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Decision Tree
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
y_dt = dt.predict(X_test)
dt_rmse = np.sqrt(mean_squared_error(y_test, y_dt))

# Random Forest
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=5,
    min_samples_leaf=2,
    random_state=42
)
rf.fit(X_train, y_train)
y_rf = rf.predict(X_test)
rf_rmse = np.sqrt(mean_squared_error(y_test, y_rf))

# Ridge Regression

from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ridge = Ridge()
ridge.fit(X_train, y_train)
y_ridge = ridge.predict(X_test)
ridge_rmse = np.sqrt(mean_squared_error(y_test, y_ridge))
ridge_r2 = r2_score(y_test, y_ridge)

# Outputs
print("Model Performance:")
print(f"Decision Tree RMSE : {dt_rmse:.3f}")
print(f"Random Forest RMSE : {rf_rmse:.3f}")
print(f"Ridge RMSE         : {ridge_rmse:.3f}")
print(f"Ridge R2 Score     : {ridge_r2:.3f}")


plt.scatter(y_test, y_rf)
plt.plot([y_test.min(), y_test.max()],[y_test.min(), y_test.max()], 'k--')
plt.xlabel("Actual Yield (g/L)")
plt.ylabel("Predicted Yield (g/L)")
plt.title("Actual vs Predicted Citric Acid Yield (Random Forest)")
plt.grid(True)
plt.show()

importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

importance.plot(kind="bar")
plt.ylabel("Importance")
plt.title("Feature Importance (Random Forest)")
plt.grid(True)
plt.show()
