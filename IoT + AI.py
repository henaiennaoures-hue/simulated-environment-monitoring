import pandas as pd
import numpy as np

data = pd.DataFrame({
    "temperature": np.random.normal(25, 5, 1000),
    "humidity": np.random.normal(50, 10, 1000),
})
data["alert"] = ((data["temperature"] > 30) | (data["humidity"] > 70)).astype(int)

data.to_csv("environment_data.csv", index=False)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("environment_data.csv")

X = df[["temperature", "humidity"]]
y = df["alert"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
import streamlit as st

st.title("🌡️ Smart Environment Monitor")

temperature = st.slider("Temperature (°C)", 0, 50, 25)
humidity = st.slider("Humidity (%)", 0, 100, 50)

prediction = model.predict([[temperature, humidity]])[0]

if prediction == 1:
    st.error("⚠️ Warning: Environment is risky!")
else:
    st.success("✅ Environment is safe.")

st.write(f"Temperature: {temperature}°C, Humidity: {humidity}%")
import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("environment_data.csv")

plt.figure(figsize=(10,5))
plt.scatter(df["temperature"], df["humidity"], c=df["alert"], cmap='coolwarm', alpha=0.7)
plt.colorbar(label="Alert (0=Safe, 1=Risk)")
plt.xlabel("Temperature (°C)")
plt.ylabel("Humidity (%)")
plt.title("Environment Data Scatter Plot")
plt.show()
import plotly.express as px

df = pd.read_csv("environment_data.csv")

fig = px.scatter(df, x="temperature", y="humidity", color="alert",
                 color_continuous_scale=["green", "red"],
                 title="Environment Data: Safe vs Risk")
fig.show()
import streamlit as st
import plotly.express as px
import pandas as pd

df = pd.read_csv("environment_data.csv")

st.title("📊 Environment Data Visualization")

fig = px.scatter(df, x="temperature", y="humidity", color="alert",
                 color_continuous_scale=["green", "red"],
                 title="Environment Data: Safe vs Risk")

st.plotly_chart(fig)

