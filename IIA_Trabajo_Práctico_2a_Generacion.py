# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown] id="v8Sa4wRPHxZL"
# # IIA 2024 - Aprendizaje Automatizado
#
# ## Introducción a Jupyter Notebooks y Generación de Datos

# %% id="UDkNZ_jzG71j"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Generic, TypeVar
from typing import Any, Optional
from typing import List, Tuple


# %% [markdown] id="ZDufflloIHHo"
# ## Diagonales
#
# Generar n datos con d inputs:
#
#   - n/2 pertenecientes a la categoría 0. Esta clase corresponde a puntos generados al azar, provenientes de una distribución normal, con centro en el (-1, -1, -1, ... , -1) y matriz de covarianza diagonal, con desviación estándar igual a C * SQRT(d).
#   - n/2 pertenecientes a la categoría 1. Esta clase corresponde a puntos generados al azar, provenientes de una distribución normal, con centro en el (1, 1, 1, ... ,1) y matriz de covarianza diagonal, con desviación estándar igual a C * SQRT(d).
#

# %% id="dFZtOrGRIOrW"
def diagonales(d: int, C: float, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Genera sampleos de dos gausianas d-dimensionales en posición diagonal
    (una respecto a la otra), con dispersión C * sqrt(d).
    Cada sampleo posee n/2 puntos.

    Argumentos:
        d: número de dimensiones
        C: constante de ajuste de dispersión
        n: número de ejemplos a generar

    Retorna:
        X: matriz con d columnas y n filas de datos
        y: arreglo de n elementos con las clases correspondientes
            a cada fila de datos
    """
    
    X = np.array([])  

    center0 = [-1 for i in range(d)]
    center1 = [ 1 for i in range(d)]
 
    datos0 = np.random.normal(center0, C * np.sqrt(d), (n//2, d)) # Quiero generar n//2 puntos randoms de d dimensiones, siguiendo una distribución normal de media centro0, y desviación estándar C * Sqrt(d)
    datos1 = np.random.normal(center1, C * np.sqrt(d), (n//2, d)) # Devuelve arrays

    
    y0 = [0 for i in range(n//2)]
    y1 = [1 for i in range(n//2)]

    X = np.vstack ((datos0, datos1)) # Para poder concatenar bien los datos
    y = np.array(y0 +  y1)


    return X, y

# %% [markdown] id="46vC4fcQJLMJ"
# Verificamos ahora los datos generados, mostrándolos con matplotlib.pyplot

# %% id="FkorNOQcJQcH"
diag_X, diag_y = diagonales(2, 0.75, 200)
plt.axis('equal')
plt.scatter(diag_X[diag_y == 0, 0], diag_X[diag_y == 0, 1], color='red')
plt.scatter(diag_X[diag_y == 1, 0], diag_X[diag_y == 1, 1], color='blue')
plt.show()

# %% [markdown] id="Dp3dOwR9IPFb"
# ## Paralelas
#
# Igual al punto anterior, pero las distribuciones tienen centro en el ( 1, 0, 0, .... , 0 ) y en el ( -1, 0, 0, .... , 0 ), respectivamente y la desviación estandar es igual a C independientemente de d.

# %% id="jSFCiGvMIT-y"
def paralelas(d: int, C: float, n: int) -> Tuple[np.ndarray, np.ndarray]:

    X, y = np.array([]), np.array([])

    center0 = [0 for i in range(d)]
    center1 = [0 for i in range(d)]

    center1[0] = 1
    center1[0] = -1

    datos0 = np.random.normal(center0, C, (n//2, d)) 
    datos1 = np.random.normal(center1, C, (n//2, d)) 


    y0 = [0 for i in range(n//2)]
    y1 = [1 for i in range(n//2)]

    X = np.vstack ((datos0, datos1)) # Para poder concatenar bien los datos
    y = np.array(y0 +  y1)


    return X, y

# %% [markdown]
# Verificamos ahora los datos generados, mostrándolos con matplotlib.pyplot

# %%
paral_X, paral_y = paralelas(2, 0.75, 200)
plt.axis('equal')
plt.scatter(paral_X[paral_y == 0, 0], paral_X[paral_y == 0, 1], color='red')
plt.scatter(paral_X[paral_y == 1, 0], paral_X[paral_y == 1, 1], color='blue')
plt.show()

# %% [markdown] id="ghtUorLAIUwD"
# ## Espirales
#
# Generar n datos. De los n puntos generados, n/2 deben pertenecer a cada clase.
#
# Los datos tienen 2 inputs, x e y, que corresponden a puntos generados al azar con una distribución UNIFORME (en dicho sistema de referencia x-y) dentro de un circulo de radio 1.
#
# El output es binario, correspondiendo la clase 0 a los puntos que se encuentran entre las curvas ro = theta/4pi y ro = (theta + pi)/4pi (en polares) y la clase 1 al resto.

# %% id="Lwc3ussYI7aE"
def espirales(n: int) -> Tuple[np.ndarray, np.ndarray]:
    X, y = np.array([]), np.array([])

    x1 = lambda theta: (theta / (4 * np.pi)) * np.cos(theta)
    y1 = lambda theta: (theta / (4 * np.pi)) * np.sin(theta)

    x2 = lambda theta: ((theta + np.pi) / (4 * np.pi)) * np.cos(theta)
    y2 = lambda theta: ((theta + np.pi) / (4 * np.pi)) * np.sin(theta)

    xMin = [x1(i) for i in np.linspace(0, 4 * np.pi, n//2)]
    yMin = [y1(i) for i in np.linspace(0, 4 * np.pi, n//2)]
    xMax = [x2(i) for i in np.linspace(-np.pi, 3 * np.pi, n//2)]
    yMax = [y2(i) for i in np.linspace(-np.pi, 3 * np.pi, n//2)]

    minP = [(i, j) for i, j in zip(xMin, yMin)]
    maxP = [(i, j) for i, j in zip(xMax, yMax)]

    xMax1 = [x1(i + np.pi) for i in np.linspace(0, 4 * np.pi, n//2)]
    yMax1 = [y1(i + np.pi) for i in np.linspace(0, 4 * np.pi, n//2)]
          
    maxP1 = [(i, j) for i, j in zip(xMax1, yMax1)]


    datos0 = np.random.uniform(minP, maxP, (n//2, 2))
    datos1 = np.random.uniform(maxP, maxP1, (n//2, 2))
#    datos1 = np.random.uniform((0, 0), (0, 0), (n//2, 2))

    y0 = [0 for i in range(n//2)]
    y1 = [1 for i in range(n//2)]

    X = np.vstack ((datos0, datos1)) # Para poder concatenar bien los datos
    y = np.array(y0 + y1)


    return X, y


# %% [markdown]
# Verificamos ahora los datos generados, mostrándolos con matplotlib.pyplot

# %%
esp_X, esp_y = espirales(10000)
plt.axis('equal')
plt.scatter(esp_X[esp_y == 0, 0], esp_X[esp_y == 0, 1], color='red')
plt.scatter(esp_X[esp_y == 1, 0], esp_X[esp_y == 1, 1], color='blue')
plt.show()
