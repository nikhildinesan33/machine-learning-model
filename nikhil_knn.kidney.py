import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv(r"C:\Users\LENOVO\Downloads\kidney_disease_dataset.csv")
print(df) 

df.shape
df.size

y = df["CKD_Status"].values.astype(int)
print(y)

x = df.drop("CKD_Status", axis=1).values.astype(int)
print(x)

from sklearn.model_selection import train_test_split
x_train , x_test , y_train , y_test = train_test_split(x,y,test_size=0.30,random_state=1)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(x_train,y_train)
y_pred = knn.predict(x_test)
y_pred

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test,y_pred)
print(cm)

# from sklearn.metrics._plot.confusion_matrix import ConfusionMatrixDisplay
# cmd = ConfusionMatrixDisplay(y_test, y_pred)
# plt.show()

from sklearn.metrics import accuracy_score
score = accuracy_score(y_test,y_pred)
print(score)

