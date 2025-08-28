import numpy as np
import pandas as pd

df1 = pd.read_csv(r"C:\Users\LENOVO\Downloads\train.csv")
print(df1)
df = df1.drop("id",axis=1)
print(df)

# df.columns = df.columns.str.strip()


print(df.isna().sum())

# print(df["Arrival Delay in Minutes"].unique())
df["Arrival Delay in Minutes"] = df["Arrival Delay in Minutes"].fillna(df["Arrival Delay in Minutes"].mean())

print(df.isna().sum())

print(df.dtypes)

from sklearn.preprocessing import LabelEncoder
lab = LabelEncoder()

df["Gender"] = lab.fit_transform(df["Gender"])
df["Customer Type"] = lab.fit_transform(df["Customer Type"])
df["Type of Travel"] =lab.fit_transform(df["Type of Travel"])
df["Class"] = lab.fit_transform(df["Class"])

print(df.dtypes)

x = df.iloc[:,:-1].values
y = df.iloc[:,-1].values

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.30,random_state=1)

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
s_model = SVC(kernel="rbf", C=1, gamma="scale")

models = [k_model,n_model,s_model]

for model in models:
    print("model is :",model)
    model.fit(x_train,y_train)
    y_pred = model.predict(x_test)

    matrix = confusion_matrix(y_test,y_pred)
    print(matrix)

    accuracy = accuracy_score(y_test,y_pred)
    print(accuracy)

    report = classification_report(y_test,y_pred)
    print(report)