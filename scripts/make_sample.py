"""Generate a synthetic taxi-like dataset for demos and tests."""
import numpy as np
import pandas as pd

N_ROWS = 200
rng = np.random.default_rng(42)

distance = rng.uniform(0.5, 20, N_ROWS).round(2)
passengers = rng.integers(1, 7, N_ROWS)
date = pd.Timestamp('2024-01-01') + pd.to_timedelta(
    rng.integers(0, 365 * 24 * 60, N_ROWS), unit='min'
)
noise = rng.normal(0, 1.5, N_ROWS)
fare = (2.5 + 1.8 * distance + 0.5 * passengers + noise).round(2)

df = pd.DataFrame({
    'distance': distance,
    'passengers': passengers,
    'fare': fare,
    'date': date.strftime('%Y-%m-%d %H:%M'),
})

# A few missing values, like in real data
df.loc[rng.choice(N_ROWS, 5, replace=False), 'distance'] = np.nan

df.to_csv('data/sample.csv', index=False)
print(f"Saved {len(df)} rows to data/sample.csv")