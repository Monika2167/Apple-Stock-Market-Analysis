import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("HistoricalQuotes.csv")
print(df.head())
print(df.columns)
df.columns = df.columns.str.strip()
print(df.columns)
df["Close/Last"] = df["Close/Last"].replace('[\$,]', '', regex=True).astype(float)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")
plt.figure(figsize=(10,5))

plt.plot(df["Date"], df["Close/Last"])

plt.title("Apple Stock Price Over Time")
plt.xlabel("Date")
plt.ylabel("Close Price")

plt.xticks(rotation=45)
plt.savefig("Date.png")
plt.show()
df["MA20"] = df["Close/Last"].rolling(20).mean()

plt.figure(figsize=(10,5))

plt.plot(df["Close/Last"], label="Close Price")
plt.plot(df["MA20"], label="20-Day MA")

plt.legend()
plt.title("Moving Average")

plt.savefig("Moving average.png")
plt.show()
df["Daily Return"] = df["Close/Last"].pct_change()

plt.figure()

plt.hist(df["Daily Return"], bins=30)

plt.title("Daily Returns")

plt.savefig("Daily returns.png")
plt.show()
df["Prev Close"] = df["Close/Last"].shift(1)
df.dropna(inplace=True)

X = df[["Prev Close"]]
y = df["Close/Last"]
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)
from sklearn.metrics import mean_absolute_error, r2_score

print("MAE:", mean_absolute_error(y_test, pred))
print("R2:", r2_score(y_test, pred))
plt.figure(figsize=(10,5))

plt.plot(y_test.values, label="Actual")
plt.plot(pred, label="Predicted")

plt.legend()
plt.title("Stock Prediction")

plt.savefig("stock prediction.png")
plt.show()