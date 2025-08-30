# -*- coding: utf-8 -*-
"""
Created on Fri Aug 29 11:27:51 2025

@author: Luan
"""

import warnings
import pandas as pd
from os import getcwd, sep
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# Ler o dataset
dataset = pd.read_csv(getcwd()+sep+"student-por.csv")

# ============================= Pré-Processamento =============================

# # Nome da coluna
# col = "Mjob"

# # Exibir valores
# print("Opções:", dataset[col].unique().tolist())

# Substituir as variáveis categóricas nominais por variáveis categóricas ordinais
dataset['school'].replace({'GP': 0, 'MS': 1}, inplace=True)
dataset['sex'].replace({'F': 0, 'M': 1}, inplace=True)
dataset['address'].replace({'U':0, 'R': 1}, inplace=True)
dataset['famsize'].replace({'GT3':0, 'LE3': 1}, inplace=True)
dataset['Pstatus'].replace({'A':0, 'T': 1}, inplace=True)
dataset['Mjob'].replace({'at_home':0, 'health': 1, 'other': 2, 'services': 3, 'teacher': 4}, inplace=True)
dataset['Fjob'].replace({'teacher':0, 'other': 1, 'services': 2, 'health': 3, 'at_home': 4}, inplace=True)
dataset['reason'].replace({'course':0, 'other': 1, 'home': 2, 'reputation': 3}, inplace=True)
dataset['guardian'].replace({'mother':0, 'father': 1, 'other': 2}, inplace=True)
dataset['schoolsup'].replace({'yes':0, 'no': 1}, inplace=True)
dataset['famsup'].replace({'yes':0, 'no': 1}, inplace=True)
dataset['paid'].replace({'yes':0, 'no': 1}, inplace=True)
dataset['activities'].replace({'yes':0, 'no': 1}, inplace=True)
dataset['nursery'].replace({'yes':0, 'no': 1}, inplace=True)
dataset['higher'].replace({'yes':0, 'no': 1}, inplace=True)
dataset['internet'].replace({'yes':0, 'no': 1}, inplace=True)
dataset['romantic'].replace({'yes':0, 'no': 1}, inplace=True)

# Atributos dos dados do dataset
X = dataset.iloc[:,0:-1]

# Classes (rótulos) dos dados do dataset
Y = dataset.iloc[:,-1]

# Separar os dados de treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.3, random_state=42)

# Normalizar com StandardScaler
scaler = StandardScaler()

# Ajusta no treino e transforma
X_train_scaled = scaler.fit_transform(X_train)

# Apenas transforma no teste (usa a mesma média/desvio do treino)
X_test_scaled = scaler.transform(X_test)

# Regressão Linear
lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train)

y_pred_lin = lin_reg.predict(X_test_scaled)

# Regressão Polinomial
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

poly_reg = LinearRegression()
poly_reg.fit(X_train_poly, y_train)

y_pred_poly = poly_reg.predict(X_test_poly)

# Árvore de decisão
tree = DecisionTreeRegressor(max_depth=5, random_state=42)
tree.fit(X_train_scaled, y_train)

y_pred_tree = tree.predict(X_test_scaled)

print("\nRegressão Linear")
print("MSE:", mean_squared_error(y_test, y_pred_lin))
print("R² :", r2_score(y_test, y_pred_lin))

print("\nRegressão Polinomial")
print("MSE:", mean_squared_error(y_test, y_pred_poly))
print("R² :", r2_score(y_test, y_pred_poly))

print("\nÁrvore de Decisão")
print("MSE:", mean_squared_error(y_test, y_pred_tree))
print("R² :", r2_score(y_test, y_pred_tree))