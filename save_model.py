import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

RANDOM_STATE = 42
FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
            "Temp difference [K]", "Power [W]"]

df = pd.read_csv("ai4i2020.csv")
df = df.drop(columns=["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"])
df["Temp difference [K]"] = (df["Process temperature [K]"]
                             - df["Air temperature [K]"])
df["Power [W]"] = (df["Torque [Nm]"] * df["Rotational speed [rpm]"]
                   * 2 * np.pi / 60)
df["Type"] = df["Type"].map({"L": 0, "M": 1, "H": 2})

X = df[FEATURES]
y = df["Machine failure"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

model = DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE)
model.fit(X_train, y_train)
print(f"Test F1 (failure class): {f1_score(y_test, model.predict(X_test)):.3f}")

joblib.dump(model, "model.joblib")
print("Saved model.joblib")

try:
    import streamlit
    st_line = f"streamlit=={streamlit.__version__}"
except ImportError:
    st_line = "streamlit"
with open("requirements.txt", "w") as f:
    f.write("\n".join([st_line,
                       f"scikit-learn=={sklearn.__version__}",
                       f"pandas=={pd.__version__}",
                       f"numpy=={np.__version__}",
                       f"joblib=={joblib.__version__}"]) + "\n")
print("Saved requirements.txt:")
print(open("requirements.txt").read())
