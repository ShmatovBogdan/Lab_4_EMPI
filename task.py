import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing

# Завдання 1
np.random.seed(42)
services = ['Auth', 'Billing', 'Inventory', 'Search', 'API Gateway']
data = 200 + 30 * np.random.randn(7, 5)
data = np.clip(data, 50, 500)
# Вставка NaN
nan_indices = [(0,0),(2,3),(5,1)]
for i,j in nan_indices:
    data[i,j] = np.nan

# Статистика
for i, svc in enumerate(services):
    col = data[:,i]
    mean = np.nanmean(col)
    median = np.nanmedian(col)
    mode = stats.mode(col, nan_policy='omit', keepdims=True).mode[0]
    gmean = stats.gmean(col[~np.isnan(col)])
    print(f"{svc}: mean={mean:.2f}, median={median:.2f}, mode={mode:.2f}, gmean={gmean:.2f}")

# Дисперсія
variances = np.nanvar(data, axis=0)

# Стовпець, де дисперсія найбольша
unstable_service = services[np.argmax(variances)]
print("Найнестабільніший сервіс:", unstable_service)

# Завдання 2
df = pd.DataFrame(data, columns=services)
filtered = df[(df['Auth'] > 180) & (df['Billing'] < 220)]
print(filtered)

# Завдання 3
hours = np.arange(24)
ser1_idx = np.sort(np.random.choice(hours, 10, replace=False))
ser2_idx = np.sort(np.random.choice(hours, 10, replace=False))
ser1 = pd.Series(np.random.randint(0,101,10), index=ser1_idx)
ser2 = pd.Series(np.random.randint(0,101,10), index=ser2_idx)
ser1.iloc[:2] = np.nan
ser2.iloc[:2] = np.nan

ser1_ffill = ser1.ffill()
ser2_bfill = ser2.bfill()

plt.figure()
ser1_ffill.plot()
plt.xticks(range(24))
plt.title("CPU Load - ffill")
plt.show()

plt.figure()
ser2_bfill.plot(style='o')
plt.xticks(range(24))
plt.title("CPU Load - bfill")
plt.show()

# Завдання 4
cal_housing = fetch_california_housing(as_frame=True)
df_h = cal_housing.frame

# Гістограми
df_h.hist(figsize=(12,8))
plt.show()

# Нові атрибути
df_h['TXPRM'] = df_h['MedInc'] / df_h['AveRooms']
df_h['TXLSTAT'] = df_h['MedInc'] / df_h['Population']

# 3D графіки

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(df_h['TXPRM'], df_h['MedHouseVal'], df_h['AveOccup'], c=df_h['Population'], cmap='viridis')
ax.set_xlabel('TXPRM')
ax.set_ylabel('MedHouseVal')
ax.set_zlabel('AveOccup')
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(df_h['TXLSTAT'], df_h['MedHouseVal'], df_h['AveRooms'], c=df_h['MedInc'], cmap='plasma')
ax.set_xlabel('TXLSTAT')
ax.set_ylabel('MedHouseVal')
ax.set_zlabel('AveRooms')
plt.show()
