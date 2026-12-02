import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("figures", exist_ok=True)  # figures used by report.tex

# Load data
fname = "eurusd_2019_2024.csv"
dates = np.genfromtxt(fname, delimiter=",", skip_header=1, usecols=0, dtype="datetime64[D]")
S = np.genfromtxt(fname, delimiter=",", skip_header=1, usecols=1)
x = np.log(S) 
r = np.diff(x)
N = len(r)

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8))

axes[0].plot(dates, S)
axes[0].set_ylabel("Price $S_n$")

# axes[1]: log price x, against dates
axes[1].plot(dates, x)
axes[1].set_ylabel("Log Price $x_n$")

# axes[2]: log returns r. Which dates go with r?
axes[2].plot(dates[1:], r)
axes[2].set_ylabel("Change Rates (daily returns) $r_n$")

plt.tight_layout()
plt.savefig("figures/task1_series.pdf")
plt.show()

b_hat = np.sum(r)/N #sample mean = estimated drift
q_hat = np.sum((r - b_hat)**2) / (N - 1) #sample variance
s_hat = np.sqrt(q_hat) #sample standard deviation

plt.figure()
plt.hist(r, bins=80, density=True)
x_grid = np.linspace(r.min(), r.max(), 200) #x-positions for drawing the curve
density = np.exp(-0.5*((x_grid - b_hat)/s_hat)**2) / (s_hat * np.sqrt(2*np.pi))
plt.plot(x_grid, density, 'r-', lw=2, label=f'N({b_hat:.2e}, {q_hat:.2e})')

print(b_hat, q_hat, s_hat)  # copy these into the report

plt.tight_layout()
plt.legend()
plt.savefig("figures/task1_hist.pdf")
plt.show()

#The ACF asks: is today's value related to the value k days ago?
def acf(u, maxlag=20):
    u = np.array(u)
    mean = np.mean(u)
    rho_u = []
    denominator = np.sum((u - mean) ** 2)
    for k in range(0,maxlag + 1):
        numerator = 0
        for j in range(0,len(u) - k):
            numerator += (u[j + k] - mean) * (u[j] - mean)
        rho_u.append(numerator/denominator)
    return rho_u

# Check that if lag is 0, the rho is 1
print(acf(r,0))

rho_r = acf(r,20)
rho_sq = acf((r - b_hat)**2, 20)

lag = np.arange(1, 21)
band = 1.96 / np.sqrt(N)

fig, axes = plt.subplots(2, 1, sharex=True)

axes[0].stem(lag, rho_r[1:])
axes[0].axhline(band, ls="--")
axes[0].axhline(-band, ls="--")
axes[0].set_ylabel("ACF of $r_n$")

axes[1].stem(lag, rho_sq[1:])
axes[1].axhline(band, ls="--")
axes[1].axhline(-band, ls="--")
axes[1].set_ylabel(r"ACF of $(r_n - \hat b)^2$")

axes[1].set_xlabel("Lag k")
plt.tight_layout()
plt.savefig("figures/task1_acf.pdf")
plt.show()

# -------------------------------------------------------------------
# Task 2
# -------------------------------------------------------------------
# In this task we are going to simulate (generate) fake data (lop-price paths) from the model
# Why simulate at all? we're really asking: is this model a good description of the real data?
# The way to find out is to let the model generate fake data and compare it with the real data. If the fake data looks like the real data, the model is reasonable. If something is clearly different, the model is missing something.
# The log price is the logarithm of the price: x_n = log S_n.
# A path is a whole series of values over time, from the first day to the last. 
# Our real data is one path
# A step is the change from one day to the next (today = yesterday + step)
# For the real data, the step is simply the log return r_n. In the model, a step is b̂ + √q̂ · ξ_n
# - b̂: the average step (the drift, almost 0)
# - √q̂ · ξ_n: a random part. ξ_n is a random number from a normal distribution, so some steps are positive, some negative, mostly small, sometimes bigger.

rng = np.random.default_rng(2026) #random number generator
n_paths = 5
xi = rng.standard_normal((n_paths, N))   # one row per path, N steps each
steps = b_hat + np.sqrt(q_hat) * xi
paths = []
for j in range(0,n_paths):
    x_i = x[0]
    path = [x_i]
    for i in range(N):
        x_i = x_i + steps[j][i]
        path.append(x_i)
    paths.append(path)

paths = np.array(paths)                      # (5, 1498)

# ---- Figure A: simulated log prices vs. real ----
plt.figure(figsize=(10, 5))
for j in range(n_paths):
    plt.plot(dates, paths[j], lw=0.8, alpha=0.7)      # fake paths, thin
plt.plot(dates, x, color="black", lw=1.5, label="Real")  # real path on top
plt.xlabel("Date")
plt.ylabel("Log price")
plt.title("Simulated log-price paths and the real record")
plt.legend()
plt.tight_layout()
plt.savefig("figures/task2_paths.pdf")
plt.show()

# ---- Figure B: real returns vs. returns of one simulated path ----
sim_r = np.diff(paths[0])                    # returns of simulated path 1

fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(10, 6))
axes[0].plot(dates[1:], r)
axes[0].set_ylabel("Real $r_n$")
axes[1].plot(dates[1:], sim_r)
axes[1].set_ylabel("Simulated $r_n$")
axes[1].set_xlabel("Date")
plt.tight_layout()
plt.savefig("figures/task2_returns.pdf")
plt.show()

# Compare the ACF of the real returns with the ACF of simulated returns, for both the returns and the squared centered returns.
rho_sim_r  = acf(sim_r, 20)
rho_sim_sq = acf((sim_r - b_hat)**2, 20)

fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10, 6))

axes[0, 0].stem(lag, rho_r[1:])
axes[0, 0].set_title("Returns")
axes[0, 0].set_ylabel("Real")

axes[0, 1].stem(lag, rho_sq[1:])
axes[0, 1].set_title("Squared centered returns")
axes[0, 1].set_ylabel("Real")

axes[1, 0].stem(lag, rho_sim_r[1:])
axes[1, 0].set_ylabel("Simulated")

axes[1, 1].stem(lag, rho_sim_sq[1:])
axes[1, 1].set_ylabel("Simulated")

# ±band lines to all four panels
for ax in axes.flat:
    ax.axhline(band, ls="--", color="gray")
    ax.axhline(-band, ls="--", color="gray")

# add xlabel "Lag k" on the bottom row
axes[1, 0].set_xlabel("Lag k")
axes[1, 1].set_xlabel("Lag k")

plt.tight_layout()
plt.savefig("figures/task2_acf.pdf")
plt.show()

# Tail fractions
# Count how often a return is far from the mean, in the real data and in the simulations, and compare it with what a normal distribution predicts.
# Here "far" means more than 3 standard deviations from b̂
# For a normal variable, this happens with probability about 0.0027 (roughly 1 day in 370)

frac_real = np.mean(np.abs(r - b_hat) > 3*s_hat)
frac_per_path = []
for j in range(n_paths):
    frac_per_path.append(np.mean(np.abs(steps[j] - b_hat) > 3 * s_hat))

print("Real data:      ", frac_real)
print("Simulated paths:", frac_per_path)
print("Normal:          0.0027")
