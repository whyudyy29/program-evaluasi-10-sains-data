# program-evaluasi-10-sains-data
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Memanggil dataset
url = "https://raw.githubusercontent.com/pplonski/datasets-for-start/refs/heads/master/red-wine-quality/winequality-red.csv"

data = pd.read_csv(url, sep=",")

# Melihat informasi dataset
print(data.info())

# Melihat ringkasan data
print(data.describe())

# Memeriksa missing value
print(data.isnull().sum())

# Menentukan variabel X dan Y
X = data.drop("quality", axis=1)
y = data["quality"]

# Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=123
)

# Membentuk model regresi
model = LinearRegression()
model.fit(X_train, y_train)

# Prediksi
y_pred = model.predict(X_test)

# Koefisien regresi
print("\nIntercept:", model.intercept_)
print("\nKoefisien regresi:")
print(pd.Series(model.coef_, index=X.columns))

# Evaluasi model
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nHasil Evaluasi Model")
print("RMSE:", rmse)
print("MAE:", mae)
print("R-squared:", r2)

# Visualisasi
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Nilai Aktual")
plt.ylabel("Nilai Prediksi")
plt.title("Aktual vs Prediksi Kualitas Wine")
plt.show()
