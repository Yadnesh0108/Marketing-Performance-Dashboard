"""Clean and standardize the raw marketing campaign dataset."""

from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/marketing_campaign_dataset.csv")
PROCESSED_PATH = Path("data/processed/marketing_campaign_cleaned.csv")


def clean_marketing_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.drop_duplicates().copy()

    if "Date" in cleaned.columns:
        cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")

    if "Acquisition_Cost" in cleaned.columns and not pd.api.types.is_numeric_dtype(cleaned["Acquisition_Cost"]):
        cleaned["Acquisition_Cost"] = pd.to_numeric(
            cleaned["Acquisition_Cost"].astype(str).str.replace(r"[$,]", "", regex=True),
            errors="coerce",
        )

    return cleaned.dropna()


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

    raw_df = pd.read_csv(RAW_PATH)
    cleaned_df = clean_marketing_data(raw_df)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(PROCESSED_PATH, index=False)
    print(f"Saved {len(cleaned_df):,} cleaned rows to {PROCESSED_PATH}")


if __name__ == "__main__":
    main()
