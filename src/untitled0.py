import numpy as np
import array as arr

a = np.zeros((2, 1, 6), int)

s = 0

for i in range(0, 6):
    a[0, 0, i] = s
    a[1, 0, i] = s + 1
    s = s + 2

g = np.array([*range(0, 50, 3), int])


B = [[1, 5, 1]]

B.append([5, 2, 3])
