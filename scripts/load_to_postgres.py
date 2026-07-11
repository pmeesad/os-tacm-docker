from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from os_tacm.db import load_csvs_to_postgres

if __name__ == "__main__":
    load_csvs_to_postgres()
