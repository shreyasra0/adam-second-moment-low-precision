import numpy as np
import matplotlib.pyplot as plt
from project import round_to_format, run_v, FORMATS
from toy_moe import train

rng = np.random.default_rng(2043)
bf16, fp16, fp32 = FORMATS["bf16"], FORMATS["fp16"], FORMATS["fp32"]

# Experiment 0
# Checks that our rounding function gives the same numbers as numpy's float16 and float32.
# It also checks three values by hand, like 0.999 turning into 1.0 in bf16.
assert round_to_format(0.999, *bf16) == 1.0
assert round_to_format(0.95, *bf16) == 0.94921875
assert round_to_format(1e-8, *fp16) == 0.0
x = np.concatenate([rng.standard_normal(10000), 10.0**rng.uniform(-9, 4, 10000)])
assert np.array_equal(round_to_format(x, *fp16), x.astype(np.float16))
assert np.array_equal(round_to_format(x, *fp32), x.astype(np.float32))

# Experiment 1
# The squared gradient is 1 for 100 steps, 100 for 20 steps, then 0 (silence).
# We plot the exact v next to v stored in bf16 or fp16 to see if the stored one gets stuck.
cases = [("bf16", 0.999, 4000), ("fp16", 0.999, 4000), ("bf16", 0.95, 200)]
fig = plt.figure(figsize=(14, 4))
for i, (name, beta2, T) in enumerate(cases):
    g2 = np.zeros(T)
    g2[:100] = 1.0
    g2[100:120] = 100.0
    exact, stored = run_v(g2, beta2, *FORMATS[name])
    axes = fig.add_subplot(1, 3, i + 1)
    axes.plot(exact, '--', color="tab:blue", label="exact")
    axes.plot(stored, '-', color="tab:orange", label="stored in " + name)
    axes.grid()
    axes.set_xlabel("step", fontsize=14)
    axes.set_ylabel("second moment $v$", fontsize=14)
    axes.set_title(name + ", $\\beta_2$ = " + str(beta2), fontsize=14)
    axes.legend(loc="upper right" if i == 2 else "center right")
fig.tight_layout()
fig.savefig("figures/fig1_stuck_v.pdf")

# Experiment 2a
# The squared gradient is a random normal squared, so v stays roughly constant.
# We compare the largest error we measure with the steady bound u/(1-beta2).
beta2_values = [0.9, 0.95, 0.99, 0.999]
bit_values = [4, 7, 10]
colors = ["tab:blue", "tab:orange", "tab:green"]
fig = plt.figure(figsize=(7, 5))
axes = fig.add_subplot(1, 1, 1)
for bits, color in zip(bit_values, colors):
    predicted = []
    measured = []
    for beta2 in beta2_values:
        g2 = rng.standard_normal(int(10 / (1 - beta2)) + 200) ** 2
        exact, stored = run_v(g2, beta2, bits, -126)
        predicted.append(2.0**-(bits + 1) / (1 - beta2))
        measured.append(np.max(np.abs(stored - exact) / exact))
    axes.loglog(predicted, measured, 'o-', color=color, label=str(bits) + " fraction bits")
line = np.array([1e-3, 1e1])
axes.loglog(line, line, 'k--', label="$u/(1-\\beta_2)$")
axes.grid()
axes.set_xlabel("$u/(1-\\beta_2)$", fontsize=14)
axes.set_ylabel("largest relative error of $v$", fontsize=14)
axes.set_title("Random gradients, $v$ roughly constant", fontsize=14)
axes.legend()
fig.tight_layout()
fig.savefig("figures/fig2a_constant.pdf")

# Experiment 2b
# A burst ends at step 120 and then the gradient is 0 for 1380 steps.
# We plot how the relative error of v grows during the silence for 4, 7 and 10 fraction bits.
g2 = np.zeros(1500)
g2[:100] = 1.0
g2[100:120] = 100.0
fig = plt.figure(figsize=(7, 5))
axes = fig.add_subplot(1, 1, 1)
for bits, color in zip(bit_values, colors):
    exact, stored = run_v(g2, 0.99, bits, -126)
    axes.semilogy(np.abs(stored - exact) / exact, color=color, label=str(bits) + " fraction bits")
axes.grid()
axes.set_xlabel("step (burst ends at 120)", fontsize=14)
axes.set_ylabel("relative error of $v$", fontsize=14)
axes.set_title("$v$ decaying, $\\beta_2$ = 0.99", fontsize=14)
axes.legend()
fig.tight_layout()
fig.savefig("figures/fig2b_decay.pdf")

# Experiment 3
# One expert gets a random number of tokens each step, with an average of lam tokens.
# We plot how much too small or too large the step is compared to the exact one.
T = 5000
lam_values = [0.01, 0.1, 1, 10]
fig = plt.figure(figsize=(7, 5))
axes = fig.add_subplot(1, 1, 1)
for name, color in [("bf16", "tab:orange"), ("fp16", "tab:green")]:
    for beta2, style in [(0.95, '--'), (0.999, '-')]:
        ratio = []
        for lam in lam_values:
            tokens = rng.poisson(lam, T)
            g2 = tokens * rng.standard_normal(T) ** 2
            exact, stored = run_v(g2, beta2, *FORMATS[name], v0=lam)
            ratio.append(np.median(np.sqrt(exact / stored)))
        axes.semilogx(lam_values, ratio, style, marker='o', color=color, label=name + ", $\\beta_2$ = " + str(beta2))
axes.grid()
axes.set_xlabel("tokens per step $\\lambda$", fontsize=14)
axes.set_ylabel("step size relative to exact", fontsize=14)
axes.set_title("Rarely used experts", fontsize=14)
axes.legend()
fig.tight_layout()
fig.savefig("figures/fig3_toy.pdf")

# Experiment 4
# We train the toy mixture of experts from toy_moe.py with v in fp32 or bf16.
# We plot the error of the rarest expert, which gets about 1% of the tokens.
fig = plt.figure(figsize=(12, 4))
for i, beta2 in enumerate([0.95, 0.999]):
    axes = fig.add_subplot(1, 2, i + 1)
    for name, style in [("fp32", '--'), ("bf16", '-')]:
        error = train(FORMATS[name], beta2, steps=1000)
        axes.semilogy(error[:, 3], style, label=name + " $v$")
    axes.grid()
    axes.set_xlabel("step", fontsize=14)
    axes.set_ylabel("error of rarest expert", fontsize=14)
    axes.set_title("$\\beta_2$ = " + str(beta2), fontsize=14)
    axes.legend()
fig.tight_layout()
fig.savefig("figures/fig4_experts.pdf")

# Experiment 5
# The squared gradient is a small constant and v starts at 0.
# We plot stored v divided by exact v after 3000 steps to see where fp16 and bf16 stop tracking it.
g2_values = np.logspace(-6, -3, 13)
fig = plt.figure(figsize=(7, 5))
axes = fig.add_subplot(1, 1, 1)
for name, color in [("fp16", "tab:green"), ("bf16", "tab:orange")]:
    ratio = []
    for g2_value in g2_values:
        exact, stored = run_v(np.full(3000, g2_value), 0.999, *FORMATS[name], v0=0.0)
        ratio.append(stored[-1] / exact[-1])
    axes.semilogx(g2_values, ratio, 'o-', color=color, label=name)
axes.axvline(2.0**-25 / 0.001, color='k', linestyle='--', label="$2^{-25}/(1-\\beta_2)$")
axes.grid()
axes.set_xlabel("constant gradient squared", fontsize=14)
axes.set_ylabel("stored $v$ / exact $v$", fontsize=14)
axes.set_title("Small gradients, $\\beta_2$ = 0.999", fontsize=14)
axes.legend()
fig.tight_layout()
fig.savefig("figures/fig5_subnormal.pdf")

print("done, figures saved in figures/")