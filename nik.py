import numpy as np
import pandas as pd

df1 = pd.read_csv(r"C:\Users\LENOVO\Downloads\train.csv")
df = df1.drop("id",axis=1)

# Handle missing values
df["Arrival Delay in Minutes"] = df["Arrival Delay in Minutes"].fillna(
    df["Arrival Delay in Minutes"].mean()
)

# Encode categorical columns
from sklearn.preprocessing import LabelEncoder
lab = LabelEncoder()

df["Gender"] = lab.fit_transform(df["Gender"])
df["Customer Type"] = lab.fit_transform(df["Customer Type"])
df["Type of Travel"] = lab.fit_transform(df["Type of Travel"])
df["Class"] = lab.fit_transform(df["Class"])

# Features & Labels
x = df.iloc[:,:-1].values
y = df.iloc[:,-1].values

# Train-Test Split
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.30, stratify=y, random_state=1
)

# 🔹 Apply SMOTE to balance only the training set
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
x_train, y_train = smote.fit_resample(x_train, y_train)

# Scale after SMOTE
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Models
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

k_model = KNeighborsClassifier(n_neighbors=7)
n_model = GaussianNB()
s_model = SVC(kernel="rbf", C=1, gamma="scale", class_weight="balanced")  # added class_weight

models = [k_model, n_model, s_model]

for model in models:
    print("🔹 Model:", model)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    # Confusion Matrix
    matrix = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", matrix)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy:", accuracy)

    # Classification Report
    report = classification_report(y_test, y_pred)
    print("Classification Report:\n", report)
    print("="*60)
