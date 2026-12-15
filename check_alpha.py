import pandas as pd

a = pd.read_csv("results_stoch/SimpleCrossingS9N1_noise0.2_L0_n0last_a0.05_e0.1_s0.csv")
b = pd.read_csv("results_stoch/SimpleCrossingS9N1_noise0.2_L0_n0last_a0.1_e0.1_s0.csv")

n_diff = (a["success_rate"] != b["success_rate"]).sum()
print(n_diff, "of", len(a), "checkpoints differ")
print("train_time identical?", (a["train_time"] == b["train_time"]).all())