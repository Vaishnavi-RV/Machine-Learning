import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pickle

dataset = pd.read_csv("Large_Linear_Regression_Dataset.csv")

independent = dataset[["x"]]
dependent = dataset[["y"]]

x_train,x_test,y_train,y_test = train_test_split(independent,dependent,test_size=0.25,random_state=0)

Regressor = LinearRegression()
Regressor.fit(x_train,y_train)

weight = Regressor.coef_
intercept = Regressor.intercept_

y_predict = Regressor.predict(x_test)

r_score = r2_score(y_predict,y_test)

filename = "finalized_Linear_Model.sav"

pickle.dump(Regressor,open(filename,'wb'))
