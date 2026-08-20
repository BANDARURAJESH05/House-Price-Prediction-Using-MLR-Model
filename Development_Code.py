'''

'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle
import sys
import warnings

class HOUSE_PREDICTION:
    def __init__(self,path):
        self.df = pd.read_csv(path)

    def split_date(self):
        try:

            self.df['date'] = pd.to_datetime(self.df['date'])  #here we convert 'date' column from text to datetime obj
            # we extract date parts from date column
            # Extract day, month, year into separate columns using .dt accessor
            self.df['day'] = self.df['date'].dt.day # here we extract day of the month
            self.df['month'] = self.df['date'].dt.month #here we extract month number
            self.df['year'] = self.df['date'].dt.year #here we extract year
            self.df = self.df.drop(columns=['date'])
            #return self.df
            #print(self.df)
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")


    def city_country_code(self):
        try:
            unique_cities = self.df['city'].unique()
            city_map = {}
            for idx, city in  enumerate(unique_cities):  #It will go through city with its index numbe
                city_map[city] = idx
            self.df['city'] = self.df['city'].map(city_map)
            self.df['country'] = self.df['country'].map({"USA":0}).astype(int)

            #print(self.df)
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")

    def splitting_data(self):
        try:
            self.X = self.df.iloc[:, 1:]
            self.y = self.df.iloc[:, 0]
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=42)
            #print(self.X_train)
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")

    def training_data_model(self):
        try:
            self.reg = LinearRegression()
            self.reg.fit(self.X_train, self.y_train)
            self.train_pred = self.reg.predict(self.X_train)
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")

    def train_accuracy_loss(self):# finding R2_score and root mean square error
        try:
            self.y_train_mean = self.y_train.mean()
            numerator = ((self.y_train - self.train_pred)**2).sum()
            denominator = ((self.y_train - self.y_train_mean)**2).sum()
            train_r2  = 1-(numerator/denominator)
            rmse = (((self.y_train - self.train_pred)**2).sum()/len(self.y_train))**1/2
            print(f"Training Accuracy: {train_r2*100}")
            print(f"Training Loss: {rmse}")
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")

    def test_accu_loss(self):
        try:
            self.test_pred = self.reg.predict(self.X_test)
            self.y_test_mean = self.y_test.mean()
            numerator = ((self.y_test - self.test_pred) ** 2).sum()
            denominator = ((self.y_test - self.y_test_mean) ** 2).sum()
            test_r2 = 1 - (numerator / denominator)
            rmse = (((self.y_test - self.test_pred) ** 2).sum() / len(self.y_test)) ** 1 / 2
            print(f"Test Accuracy: {test_r2 * 100}")
            print(f"Test Loss: {rmse}")
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")

    def pickle_file(self):
        try:
            with open("MLR.pkl", "wb") as f:
                pickle.dump(self.reg, f)
            with open("MLR.pkl", "rb") as t:
                m = pickle.load(t)

            #print(self.X_train.columns)
            bedrooms = 3
            bathrooms = 2
            sqft_living = 1500
            sqft_lot = 1200
            floors = 3
            waterfront = 0
            view = 4
            condition = 5
            sqft_above = 1200
            sqft_basement = 1300
            yr_built = 1995
            yr_renovated = 2005
            city = 25
            country = 0
            day = 5
            month = 5
            year = 2004
            price_pred = m.predict([[bedrooms, bathrooms , sqft_living , sqft_lot , floors ,
            waterfront , view , condition , sqft_above , sqft_basement ,
            yr_built , yr_renovated , city , country , day , month , year ]])

            print(f"House Price prediction:{price_pred}")
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")

            warnings.filterwarnings("ignore")



if __name__ == "__main__":
    obj = HOUSE_PREDICTION("data.csv")
    obj.split_date()
    obj.city_country_code()
    obj.splitting_data()
    obj.training_data_model()
    obj.train_accuracy_loss()
    obj.test_accu_loss()
    obj.pickle_file()





