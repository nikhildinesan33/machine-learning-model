import numpy as np
import pandas as pd

df1 = pd.read_csv("/content/synthetic_asthma_dataset.csv")
df1
df = df1.drop("Patient_ID",axis=1)
df
df["Allergies"].unique()
df["Allergies"] = df["Allergies"].fillna(df["Allergies"].mode()[0])
df["Comorbidities"] = df["Comorbidities"].fillna(df["Comorbidities"].mode()[0])
df["Asthma_Control_Level"] = df["Asthma_Control_Level"].fillna(df["Asthma_Control_Level"].mode()[0])
from sklearn.preprocessing import LabelEncoder
lab = LabelEncoder()
df["Gender"] = lab.fit_transform(df["Gender"])
df["Smoking_Status"] = lab.fit_transform(df["Smoking_Status"])
df["Allergies"] = lab.fit_transform(df["Allergies"])
df["Air_Pollution_Level"] = lab.fit_transform(df["Air_Pollution_Level"])
df["Physical_Activity_Level"] = lab.fit_transform(df["Physical_Activity_Level"])
df["Occupation_Type"] = lab.fit_transform(df["Occupation_Type"])
df["Comorbidities"] = lab.fit_transform(df["Comorbidities"])
df["Asthma_Control_Level"] = lab.fit_transform(df["Asthma_Control_Level"])
y = df["Has_Asthma"].values
x = df.drop("Has_Asthma",axis=1).values
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test =train_test_split(x,y,test_size=0.30,random_state=42)
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report
k_model = KNeighborsClassifier(n_neighbors=7)
n_model = GaussianNB()
s_model = SVC()
models = [k_model,n_model,s_model]
for model in models:
  print("model name:",model)
  model.fit(x_train,y_train)
  y_pred = model.predict(x_test)

  matrix = confusion_matrix(y_test,y_pred)
  print(matrix)

  accuracy = accuracy_score(y_test,y_pred)
  print(accuracy)

  report = classification_report(y_test,y_pred)
  print(report)