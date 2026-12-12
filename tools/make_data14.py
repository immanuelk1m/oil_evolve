"""Write harf_task/data14/: df.csv with dt + the 14 allowed variables (rows and values unchanged), fold_table link."""
from pathlib import Path

import pandas as pd

from harf_runtime.constants import ALLOWED_VARIABLES

TASK = Path(__file__).resolve().parents[1] / "harf_task"


def main() -> None:
    src, out = TASK / "data", TASK / "data14"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(src / "df.csv", dtype=str, keep_default_na=False)  # strings: values are copied byte-exact
    df[["dt", *ALLOWED_VARIABLES]].to_csv(out / "df.csv", index=False)
    link = out / "fold_table.csv"
    if not link.exists():
        link.symlink_to((src / "fold_table.csv").resolve())
    print(f"{out / 'df.csv'}: {len(df)} rows, {len(ALLOWED_VARIABLES)} variables")


if __name__ == "__main__":
    main()
