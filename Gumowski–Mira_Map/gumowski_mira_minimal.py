import matplotlib.pyplot as plt

a, b, mu = 0.009, 0.05, -0.801   # values quoted in a Wikipedia image caption
x, y = 1.0, 1.0                   # start point
dot_size = 1.0                    # size of each dot: try 0.3 to 3

def f(x):
    return mu * x + 2 * (1 - mu) * x * x / (1 + x * x)

xs, ys = [], []
for i in range(100_000):
    x_new = y + a * (1 - b * y * y) * y + f(x)
    y = -x + f(x_new)
    x = x_new
    if i >= 2000:                 # skip the first 2000 hops
        xs.append(x)
        ys.append(y)

plt.figure(figsize=(10, 7))
plt.scatter(xs, ys, s=dot_size, color='black', linewidths=0)
plt.gca().set_aspect('equal')
plt.show()
