from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine

from .paths import SYNTHETIC_DIR, PROCESSED_DIR


def database_url() -> str:
    user = os.getenv("POSTGRES_USER", "ostacm")
    password = os.getenv("POSTGRES_PASSWORD", "ostacm_password")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB", "ostacm")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"


def load_csvs_to_postgres(data_dirs=(SYNTHETIC_DIR, PROCESSED_DIR)) -> None:
    engine = create_engine(database_url())
    for data_dir in data_dirs:
        for csv in sorted(Path(data_dir).glob("*.csv")):
            table_name = csv.stem
            df = pd.read_csv(csv)
            df.to_sql(table_name, engine, if_exists="replace", index=False)
            print(f"Loaded {csv} -> {table_name} ({len(df)} rows)")


if __name__ == "__main__":
    load_csvs_to_postgres()
