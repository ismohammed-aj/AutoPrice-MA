"""AutoPrice MA | Reproduce notebook 02 without overwriting its exports."""
import pandas as pd
from . import config

TEXT = ["Brand", "Model", "Fuel", "Gearbox", "Condition", "First Owner",
        "Origin", "Location", "Sector"]


def clean_data(raw):
    """Apply MUCars 2024 training-data rules and preserve source row indices."""
    target = config.TARGET_COLUMN
    low = getattr(config, "MIN_PRICE", 10_000)
    high = getattr(config, "MAX_PRICE", 2_000_000)
    d = raw.dropna(subset=[target]).drop_duplicates()
    d = d.loc[d[target].between(low, high)].copy()
    before = d[["Year", "Mileage", "Fiscal Power"]].isna()

    year = d["Year"].astype("string")
    d["Year_Is_Grouped"] = year.str.contains("ou plus ancien", case=False, na=False).astype(int)
    d["Year"] = year.str.extract(r"(\d{4})", expand=False).astype("Int64")

    # Closed intervals use their midpoint. Open intervals retain a flag.
    km = d["Mileage"].astype("string").str.replace(r"\s+", "", regex=True)
    bounds = km.str.extract(r"^(\d+)-(\d+)$").astype("Float64")
    opened = km.str.fullmatch("Plusde500000", case=False, na=False)
    d["Mileage_Is_Open"] = opened.astype(int)
    d["Mileage"] = ((bounds[0] + bounds[1]) / 2).mask(opened, 500_000)

    power = d["Fiscal Power"].astype("string")
    d["Fiscal_Power_Is_Open"] = power.str.contains("Plus de", case=False, na=False).astype(int)
    d["Fiscal Power"] = power.str.extract(r"(\d+)", expand=False).astype("Int64")
    if not before.equals(d[before.columns].isna()):
        raise ValueError("Unexpected numeric format. Inspect the source CSV.")

    for col in TEXT:
        d[col] = (d[col].astype("string").str.strip()
                  .str.replace(r"\s+", " ", regex=True).replace("", pd.NA))
    misplaced = d["Fuel"].str.fullmatch(r"[0-9 ]+\s*-\s*[0-9 ]+", na=False)
    missing = d[["Brand", "Model", "Mileage"]].isna().all(axis=1)
    d = d.loc[~(misplaced & missing)].copy()
    d["Fuel"] = d["Fuel"].replace({"Electrique": "Electric"})
    d["Brand"] = d["Brand"].replace({"mini": "MINI", "lancia": "Lancia"})
    return d


def verify_export():
    """Compare every row and column against the CSV from notebook 02."""

    # Apply automated data cleaning
    actual = clean_data(
        pd.read_csv(config.RAW_DATA_PATH)
    ).reset_index(drop=True)

    # Load cleaned dataset exported from notebook 02
    saved = pd.read_csv(
        config.CLEAN_DATA_PATH,
        dtype={
            "Brand": "string",
            "Model": "string"
        }
    )

    # Compare both datasets
    pd.testing.assert_frame_equal(
        actual,
        saved,
        check_dtype=False,
        check_exact=True
    )

    # Display validation result
    print(
        f"Notebook 02 and cleaning module agree: {actual.shape}"
    )


if __name__ == "__main__":
    verify_export()