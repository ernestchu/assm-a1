import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['lines.markersize'] = 2

def plot_contours(ax, func, lim=3):
    x = np.linspace(-lim, lim, 200)
    y = np.linspace(-lim, lim, 200)
    X, Y = np.meshgrid(x, y)
    Z = func(X, Y)
    ax.contour(X, Y, Z, levels=20, cmap="coolwarm")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

def f_min(x, y):  # minimization
    return x**2 + y**2

def f_max(x, y):  # maximization
    return -x**2 - y**2

def run_optimization(func_torch, maximize=False, momentum=0.0, weight_decay=0.0, steps=50):
    # initialize variables
    xy = torch.tensor([2.0, 2.0], requires_grad=True)

    optimizer = optim.SGD(
        [xy],
        lr=1e-2,
        momentum=momentum,
        weight_decay=weight_decay,
        maximize=maximize
    )

    trajectory = [xy.detach().numpy().copy()]

    for _ in range(steps):
        optimizer.zero_grad()
        loss = func_torch(xy[0], xy[1])
        loss.backward()
        xy.grad += torch.randn_like(xy)  # perturb grad for better visualization
        optimizer.step()
        trajectory.append(xy.detach().numpy().copy())

    return np.array(trajectory)

fig, axs = plt.subplots(1, 3, figsize=(15, 5))

# (a) Vary momentum
ax = axs[0]
plot_contours(ax, f_min)
for m in [0.0, 0.9]:
    traj = run_optimization(lambda x, y: x**2 + y**2, momentum=m)
    ax.plot(traj[:, 0], traj[:, 1], marker="o", label=f"momentum={m}")
ax.set_title("(a) Minimization: varying momentum")
ax.legend()

# (b) Add weight decay
ax = axs[1]
plot_contours(ax, f_min)
traj = run_optimization(lambda x, y: x**2 + y**2, momentum=0.9)
ax.plot(traj[:, 0], traj[:, 1], marker="o", label="momentum=0.9, wd=0.0")
traj = run_optimization(lambda x, y: x**2 + y**2, momentum=0.9, weight_decay=0.1)
ax.plot(traj[:, 0], traj[:, 1], marker="o", label="momentum=0.9, wd=0.1")
ax.set_title("(b) Varying weight decay")
ax.legend()

# (c) Maximization
ax = axs[2]
plot_contours(ax, f_max)
traj = run_optimization(lambda x, y: -x**2 - y**2, maximize=True, momentum=0.9)
ax.plot(traj[:, 0], traj[:, 1], marker="o", label="maximize=True")
ax.set_title("(c) Maximization")
ax.legend()

plt.tight_layout()
plt.savefig("q3.3-sgd.pdf")
