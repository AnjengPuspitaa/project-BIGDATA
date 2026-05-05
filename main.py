import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

#Load Dataset
df = pd.read_csv('dataset/train.csv')

print("=== Data Awal ===")
print(df.head())
print(df.info())

selected_columns =[
    'SalePrice',
    'OverallQual',
    'GrLivArea',
    'GarageCars',
    'TotalBsmtSF',
    'YearBuilt',
    'Neighborhood',
    'HouseStyle'
]

df = df[selected_columns]

print("=== Data Terpilih ===")
print(df.head())
print(df.info())

print("=== Missing Value Awal ===")
print(df.isnull().sum())

#Buat Missing Value
df_missing = df.copy()
for col in df_missing.columns:
    df_missing.loc[df_missing.sample(frac=0.05).index, col] = np.nan

print("=== Missing Value Terpilih ===")
print(df_missing.isnull().sum())

#Penanganan Missing Value
# imputasi mean
df_mean = df_missing.copy()

for col in df_mean.select_dtypes(include=np.number).columns:
    df_mean[col] = df_mean[col].fillna(df_mean[col].mean())

print("\n=== Missing Value Setelah Imputasi Mean ===")
print(df_mean.isnull().sum())

# imputasi median
df_median = df_missing.copy()

for col in df_median.select_dtypes(include=np.number).columns:
    df_median[col] = df_median[col].fillna(df_median[col].median())

print("\n=== Missing Value Setelah Imputasi Median ===")
print(df_median.isnull().sum())

# imputasi kategorik
for col in df_mean.select_dtypes(include='object').columns:
    df_mean[col] = df_mean[col].fillna(df_mean[col].mode()[0])

for col in df_median.select_dtypes(include='object').columns:
    df_median[col] = df_median[col].fillna(df_median[col].mode()[0])

print("\n=== Missing Value Setelah Imputasi Kategorik ===")
print(df_mean.isnull().sum())
print(df_median.isnull().sum())

#Transformasi Data
#Encoding
df_mean_encoded = pd.get_dummies(df_mean, drop_first=True)
df_median_encoded = pd.get_dummies(df_median, drop_first=True)

print("\n=== Data Setelah Encoding (Mean) ===")
print(df_mean_encoded.head())

#Normalisasi
scaler = MinMaxScaler()
df_mean_scaled = pd.DataFrame(
    scaler.fit_transform(df_mean_encoded),
    columns=df_mean_encoded.columns
)

df_median_scaled = pd.DataFrame(
    scaler.fit_transform(df_median_encoded),
    columns=df_median_encoded.columns
)

print("\n=== Data Setelah Scaling (Mean) ===")
print(df_mean_scaled.head())

#Model dan Analisis Data
#Split Data
X_mean = df_mean_scaled.drop('SalePrice', axis=1)
y_mean = df_mean_scaled['SalePrice']

X_median = df_median_scaled.drop('SalePrice', axis=1)
y_median = df_median_scaled['SalePrice']

# Split 80% train, 20% test
X_train_mean, X_test_mean, y_train_mean, y_test_mean = train_test_split(
    X_mean, y_mean, test_size=0.2, random_state=42
)

X_train_median, X_test_median, y_train_median, y_test_median = train_test_split(
    X_median, y_median, test_size=0.2, random_state=42
)

print("\n=== Data Split Selesai ===")

#Model
model_mean = LinearRegression()
model_mean.fit(X_train_mean, y_train_mean)

y_pred_mean = model_mean.predict(X_test_mean)

model_median = LinearRegression()
model_median.fit(X_train_median, y_train_median)

y_pred_median = model_median.predict(X_test_median)

#Evaluasi
mse_mean = mean_squared_error(y_test_mean, y_pred_mean)
r2_mean = r2_score(y_test_mean, y_pred_mean)

print("\n=== Evaluasi Mean ===")
print("MSE:", mse_mean)
print("R2:", r2_mean)

mse_median = mean_squared_error(y_test_median, y_pred_median)
r2_median = r2_score(y_test_median, y_pred_median)

print("\n=== Evaluasi Median ===")
print("MSE:", mse_median)
print("R2:", r2_median)

#Visualisas
# 1. Histogram SalePric
plt.figure()
plt.hist(df['SalePrice'], bins=30)
plt.title('Distribusi Harga Rumah')
plt.xlabel('SalePrice')
plt.ylabel('Frekuensi')

plt.savefig('Hasil/histogram_saleprice.png')
plt.close()

# 2. Scatter GrLivArea vs SalePric
plt.figure()
plt.scatter(df['GrLivArea'], df['SalePrice'])
plt.title('GrLivArea vs SalePrice')
plt.xlabel('GrLivArea')
plt.ylabel('SalePrice')

plt.savefig('Hasil/scatter_grlivarea.png')
plt.close()

# 3. Actual vs Predicted Mean
plt.figure()
plt.scatter(y_test_mean, y_pred_mean)
plt.title('Actual vs Predicted (Mean)')
plt.xlabel('Actual')
plt.ylabel('Predicted')

plt.savefig('Hasil/actual_vs_pred_mean.png')
plt.close()

# 4. Actual vs Predicted Median
plt.figure()
plt.scatter(y_test_median, y_pred_median)
plt.title('Actual vs Predicted (Median)')
plt.xlabel('Actual')
plt.ylabel('Predicted')

plt.savefig('Hasil/actual_vs_pred_median.png')
plt.close()


print("\n=== Visualisasi berhasil disimpan di folder Hasil ===")