"""
STEP 1: Explore the Socrata APIs by hand, before any agent exists.

Each section below becomes one of your 4 tools later:
  1) catalog search      -> tools: search_catalog()
  2) column inspector    -> tools: inspect_columns()
  3) SODA query          -> tools: query_soda()
  4) local SQL (DuckDB)  -> tools: run_sql()

Run:  python scripts/step1_explore.py
"""
import os

import duckdb
import polars as pl
import requests

DOMAIN = "data.cityofnewyork.us"
DATASET_ID = "erm2-nwe9"  # NYC 311 Service Requests (2010 to present)

# Optional app token (free). Raises your rate limit. Put it in a .env file or env var.
TOKEN = os.environ.get("SOCRATA_APP_TOKEN")
HEADERS = {"X-App-Token": TOKEN} if TOKEN else {}


# ---------------------------------------------------------------
# 1) CATALOG SEARCH: which datasets match a keyword?
# ---------------------------------------------------------------
def search_catalog(keyword: str, limit: int = 5) -> list[dict]:
    url = "https://api.us.socrata.com/api/catalog/v1"
    params = {"domains": DOMAIN, "q": keyword, "only": "datasets", "limit": limit}
    r = requests.get(url, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    out = []
    for item in r.json()["results"]:
        res = item["resource"]
        out.append({"id": res["id"], "name": res["name"], "description": (res.get("description") or "")[:120]})
    return out


# ---------------------------------------------------------------
# 2) COLUMN INSPECTOR: what fields does a dataset have?
# ---------------------------------------------------------------
def inspect_columns(dataset_id: str) -> list[dict]:
    url = f"https://{DOMAIN}/api/views/{dataset_id}.json"
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return [
        {"field": c["fieldName"], "type": c["dataTypeName"]}
        for c in r.json().get("columns", [])
    ]


# ---------------------------------------------------------------
# 3) SODA QUERY: pull rows using SoQL ($select, $where, $limit)
# ---------------------------------------------------------------
def query_soda(dataset_id: str, select: str, where: str, limit: int = 5000) -> pl.DataFrame:
    url = f"https://{DOMAIN}/resource/{dataset_id}.json"
    params = {"$select": select, "$where": where, "$limit": limit}
    r = requests.get(url, params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    rows = r.json()
    return pl.DataFrame(rows) if rows else pl.DataFrame()


if __name__ == "__main__":
    # --- 1) search
    print("\n=== Catalog search: 'noise' ===")
    for d in search_catalog("noise"):
        print(d["id"], "|", d["name"])

    # --- 2) inspect columns of the 311 dataset
    print(f"\n=== Columns in {DATASET_ID} ===")
    cols = inspect_columns(DATASET_ID)
    for c in cols:
        print(c["field"], "-", c["type"])
    # NOTE: look for a 'neighborhood' column. If it isn't there, your agent
    # has to use borough / zip / community board instead. That is the kind of
    # gap the fallback loop and validation check exist for.

    # --- 3) pull a small sample of noise complaints
    print("\n=== Sample SODA query ===")
    df = query_soda(
        DATASET_ID,
        select="created_date, complaint_type, borough, incident_zip",
        where="created_date >= '2024-01-01T00:00:00' AND complaint_type like 'Noise%'",
        limit=5000,
    )
    print(df.shape)
    print(df.head())

    # --- Polars: clean the date and make a month column
    df = df.with_columns(
        pl.col("created_date").str.slice(0, 10).str.to_date().alias("day")
    ).with_columns(pl.col("day").dt.truncate("1mo").alias("month"))

    # --- 4) DuckDB: run SQL directly on the Polars DataFrame
    print("\n=== DuckDB: complaints per borough per month ===")
    result = duckdb.sql(
        """
        SELECT borough, month, COUNT(*) AS n
        FROM df
        GROUP BY borough, month
        ORDER BY borough, month
        """
    ).pl()
    print(result.head(10))

    # --- A first "check": row count and date coverage (becomes your validation step)
    print("\n=== Basic validation ===")
    print("rows:", df.height)
    print("date range:", df["day"].min(), "to", df["day"].max())
