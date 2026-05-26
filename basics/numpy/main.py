import matplotlib.pyplot as plt

import numpy as np

# vector
x = np.array([1, 2, 3])
# array
y = np.array([1, 2, 3], [4, 5, 6])
# tensor
z = np.array([1, 2, 3], [4, 5, 6], [7, 8, 9])

# 2 = scalar
print(x / 2)

# broadcast
# output = [[10 20 30] [40 50 60] [70 80 90]]
print(z * 10)

a = np.arange(0, 6, 0.1)
b = np.sin(a)
plt.plot(a, b)
plt.show()
