import pandas as pd

# Read the CSV
df = pd.read_csv("combined_pulse_data.csv")

# Filter rows with Flux < 1.5 Jy (1500 mJy)
filtered_df = df[df["Flux (mJy)"] < 1500]

# Write to a new CSV
filtered_df.to_csv("flux_mean_1Jy.csv", index=False)

