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
#   - n/2 pertenecientes a la categoría 0. Esta clase corresponde a puntos generados al azar, provenientes de una distribución normal, 
#     con centro en el (-1, -1, -1, ... , -1) y matriz de covarianza diagonal, con desviación estándar igual a C * SQRT(d).
#
#   - n/2 pertenecientes a la categoría 1. Esta clase corresponde a puntos generados al azar, provenientes de una distribución normal, 
#     con centro en el (1, 1, 1, ... ,1) y matriz de covarianza diagonal, con desviación estándar igual a C * SQRT(d).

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
 
    datos0 = np.random.normal(center0, C * np.sqrt(d), (n//2, d)) # Quiero generar n//2 puntos randoms de d dimensiones, 
                                                                  # siguiendo una distribución normal de media centro0, y desviación estándar C * Sqrt(d)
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
# Igual al punto anterior, pero las distribuciones tienen centro en el ( 1, 0, 0, .... , 0 ) y en el ( -1, 0, 0, .... , 0 ), 
# respectivamente y la desviación estandar es igual a C independientemente de d.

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
def entre_curvas(rho, theta):
  rho_1 = theta/(4*math.pi)
  rho_2 = (theta + math.pi)/(4*math.pi)
  rho_3 = (theta + 2*math.pi)/(4*math.pi)
  rho_4 = (theta + 3*math.pi)/(4*math.pi)
  rho_5 = (theta + 4*math.pi)/(4*math.pi)
  rho_6 = (theta + 5*math.pi)/(4*math.pi)
  return (rho_1 < rho and rho < rho_2) or (rho_3 < rho and rho < rho_4) or (rho_5 < rho and rho < rho_6)


def espirales(n):

  inputs = []
  outputs = []

  cat0_t = 0
  cat1_t = 0
  while cat0_t + cat1_t != n:
    rho = math.sqrt(np.random.uniform())
    theta = np.random.uniform(-math.pi, math.pi)

    x = rho * math.cos(theta)
    y = rho * math.sin(theta)

    if entre_curvas(rho, theta) and cat0_t < n//2:
      inputs.append([x,y])
      outputs.append(0)
      cat0_t = cat0_t + 1
    elif (not entre_curvas(rho, theta)) and cat1_t < n//2:
      inputs.append([x,y])
      outputs.append(1)
      cat1_t = cat1_t + 1

  return pd.DataFrame({'input': inputs, 'output': outputs})



# %% [markdown]
# Verificamos ahora los datos generados, mostrándolos con matplotlib.pyplot

# %%
diag_df = espirales(5000)

# diferenciar entre clase 0 y clase 1
c0 = diag_df.loc[diag_df['output'] == 0]
c1 = diag_df.loc[diag_df['output'] == 1]

xs0 = [e[0] for e in c0['input'].values.tolist()]
ys0 = [e[1] for e in c0['input'].values.tolist()]

xs1 = [e[0] for e in c1['input'].values.tolist()]
ys1 = [e[1] for e in c1['input'].values.tolist()]

plt.scatter(xs0, ys0, color='red')
plt.scatter(xs1, ys1, color='blue')
plt.show()