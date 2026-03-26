import pandas as pd

# Read the CSV
df = pd.read_csv("7Dec2023_burst_properties.txt")

# Filter rows with Flux < 1.5 Jy (1500 mJy)
filtered_df = df[df["Envelope_PeakFlux(Jy)"] > 5500]

# Write to a new CSV
filtered_df.to_csv("flux_mean_5Jy.csv", index=False)

