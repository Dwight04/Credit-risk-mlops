import os
import zipfile
import subprocess
from pathlib import Path

RAW_DATA_DIR = Path("data/raw")

def download_data():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    kaggle_token = os.environ.get("KAGGLE_KEY")
    if not kaggle_token:
        raise ValueError("KAGGLE_KEY environment variable must be set ")
    
    print("Downloading data from Kaggle...")
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", "GiveMeSomeCredit", "-p", str(RAW_DATA_DIR)],
        env={**os.environ, "KAGGLE_API_TOKEN": kaggle_token},
        check=True,
    )
    output_path = RAW_DATA_DIR / "GiveMeSomeCredit.zip"
    
    print("Unzipping...")
    with zipfile.ZipFile(output_path, "r") as z:
        z.extractall(RAW_DATA_DIR)
    output_path.unlink()
    print("Files available:")
    for f in RAW_DATA_DIR.iterdir():
        print(f"  {f.name}")

if __name__ == "__main__":
    download_data()
