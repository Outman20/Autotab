import pandas as pd

SOURCE = r"C:\Users\outma\Desktop\Proyectos\nyc-taxi-data-analysis\data\yellow_tripdata_2025-01.parquet"

df = pd.read_parquet(SOURCE)
print(f"Loaded {len(df)} rows")

COLUMNS = ["tpep_pickup_datetime", "trip_distance", "passenger_count",
           "PULocationID", "DOLocationID", "payment_type", "fare_amount"]

df = df[COLUMNS]
df = df[(df["fare_amount"] > 0) & (df["trip_distance"] > 0)]

sample = df.sample(n=5000, random_state=42)
sample.to_csv("data/taxi_sample.csv", index=False)
print(f"Saved {len(sample)} rows to data/taxi_sample.csv")