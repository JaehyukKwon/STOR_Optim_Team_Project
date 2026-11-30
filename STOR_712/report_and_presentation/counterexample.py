import numpy as np
import matplotlib.pyplot as plt

def f(x, mode = 1):
    if mode == 1: 
        # function evaluation
        if x < 1.: 
            return 12.5 * (x ** 2)
        elif x < 2.5: 
            return 0.5 * ((x - 1.) ** 2) + 24. * (x - 1.) + 12.5
        else: 
            return 12.5 * ((x - 2.) ** 2) - 24. * (x - 2.) + 36.5
    else: 
        # gradient computation
        if x < 1.:
            return 25. * x
        elif x < 2: 
            return 24. * x
        else: 
            return 25. * x - 24.
    

x_grid = np.arange(500) * 0.01
y_grid = np.asarray([f(x) for x in x_grid])
plt.plot(x_grid, y_grid)
plt.show()