import numpy as np
import pandas as pd

df = pd.read_csv(r"C:\Users\LENOVO\Downloads\personality_dataset.csv")
print(df)


from sklearn.preprocessing import LabelEncoder
lab = LabelEncoder()

df["Stage_fear"] = lab.fit_transform(df["Stage_fear"])
df["Drained_after_socializing"] = lab.fit_transform(df["Drained_after_socializing"])

print(df)
print(df.dtypes)

print(df.isna().sum())

df["Time_spent_Alone"] = df["Time_spent_Alone"].fillna(df["Time_spent_Alone"].mean())

df["Social_event_attendance"] = df["Social_event_attendance"].fillna(df["Social_event_attendance"].mean())

df["Going_outside"] = df["Going_outside"].fillna(df["Going_outside"].mean())

df["Friends_circle_size"] = df["Friends_circle_size"].fillna(df["Friends_circle_size"].mean())

df["Post_frequency"] = df["Post_frequency"].fillna(df["Post_frequency"].mean())

print(df.isna().sum())

x = df.iloc[:,:-1].values

y = df.iloc[:,-1].values

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.30,random_state=42)

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
sc.fit(x_train)
x_train = sc.transform(x_train)
x_test = sc.transform(x_test)
from sklearn.naive_bayes import GaussianNB
model = GaussianNB()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)

from sklearn.metrics import accuracy_score,confusion_matrix
cm = confusion_matrix(y_test,y_pred)
print(cm)
accuracy = accuracy_score(y_test,y_pred)
print("accuracy:",accuracy)