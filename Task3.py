import pandas as pd

df = pd.read_csv("mobile_price_dataset.csv")

print(df.columns)
df.columns = df.columns.str.strip()
X = df.drop("Price_USD", axis=1)
y = df["Price_USD"]
X = df.drop(["Price_USD", "Brand", "Model", "OS"], axis=1)
y = df["Price_USD"]
import pandas as pd

df = pd.read_csv("mobile_price_dataset.csv")

print(df.columns)

# Features & Target
X = df.drop(["Price_USD", "Brand", "Model", "OS"], axis=1)
y = df["Price_USD"]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)
import matplotlib.pyplot as plt

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Price")
plt.show()
