"""Dataset loading utilities for CSV, TSV, Parquet, and built-in sample datasets."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetInfo:
    """Metadata describing a loaded dataset."""

    name: str
    source_type: str
    file_size_bytes: int
    delimiter: Optional[str] = None
    encoding: Optional[str] = None


def _detect_delimiter(sample_text: str) -> str:
    """Infer the most likely delimiter from a text sample."""
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        candidates = [",", ";", "\t", "|"]
        counts = {delim: sample_text.count(delim) for delim in candidates}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _try_parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Convert object columns that look strongly like dates into datetime64."""
    result = df.copy()
    for col in result.select_dtypes(include=["object", "string"]).columns:
        non_null = result[col].dropna()
        if non_null.empty:
            continue
        sample = non_null.astype(str).head(50)
        # Require typical date separators so plain numbers or IDs aren't coerced.
        if not sample.str.contains(r"[-/:T]").any():
            continue
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.85:
            full_parsed = pd.to_datetime(result[col], errors="coerce", format="mixed")
            if full_parsed.notna().sum() >= non_null.shape[0] * 0.8:
                result[col] = full_parsed
    return result


def load_uploaded_bytes(
    raw_bytes: bytes,
    filename: str,
    delimiter_override: Optional[str] = None,
    parse_dates: bool = True,
) -> tuple[pd.DataFrame, DatasetInfo]:
    """Load CSV, TSV, or Parquet bytes into a DataFrame with metadata."""
    lower_name = filename.lower()
    size_bytes = len(raw_bytes)

    if lower_name.endswith(".parquet") or lower_name.endswith(".pq"):
        df = pd.read_parquet(io.BytesIO(raw_bytes))
        if parse_dates:
            df = _try_parse_datetimes(df)
        return df, DatasetInfo(
            name=filename,
            source_type="Parquet",
            file_size_bytes=size_bytes,
        )

    if lower_name.endswith((".csv", ".tsv", ".txt")):
        encodings = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
        decoded_text: Optional[str] = None
        used_encoding = "utf-8"

        for enc in encodings:
            try:
                decoded_text = raw_bytes.decode(enc)
                used_encoding = enc
                break
            except UnicodeDecodeError:
                continue

        if decoded_text is None:
            decoded_text = raw_bytes.decode("latin-1", errors="replace")
            used_encoding = "latin-1"

        if delimiter_override and delimiter_override != "Auto":
            delimiter = "\t" if delimiter_override == "\\t" else delimiter_override
        elif lower_name.endswith(".tsv"):
            delimiter = "\t"
        else:
            sample = "\n".join(decoded_text.splitlines()[:25])
            delimiter = _detect_delimiter(sample)

        df = pd.read_csv(io.StringIO(decoded_text), sep=delimiter, low_memory=False)
        if parse_dates:
            df = _try_parse_datetimes(df)

        return df, DatasetInfo(
            name=filename,
            source_type="TSV" if delimiter == "\t" else "CSV",
            file_size_bytes=size_bytes,
            delimiter=delimiter,
            encoding=used_encoding,
        )

    raise ValueError(
        f"Unsupported file format for '{filename}'. Please upload a .csv, .tsv, or .parquet file."
    )


def generate_sample_dataset(sample_name: str) -> tuple[pd.DataFrame, DatasetInfo]:
    """Generate deterministic, realistic sample datasets for one-click exploration."""
    rng = np.random.default_rng(42)

    if sample_name == "E-Commerce Orders (1,500 rows)":
        n = 1500
        dates = pd.date_range("2025-01-01", periods=365, freq="D")
        order_dates = rng.choice(dates, size=n)
        categories = np.array(["Electronics", "Home & Kitchen", "Apparel", "Sports", "Books"])
        regions = np.array(["North America", "Europe", "APAC", "LATAM"])
        channels = np.array(["Organic Search", "Paid Ads", "Email", "Referral", "Direct"])
        statuses = np.array(["Completed", "Completed", "Completed", "Returned", "Cancelled"])

        cat = rng.choice(categories, size=n, p=[0.28, 0.24, 0.22, 0.14, 0.12])
        base_price_map = {
            "Electronics": 240.0,
            "Home & Kitchen": 85.0,
            "Apparel": 60.0,
            "Sports": 110.0,
            "Books": 28.0,
        }
        base_prices = np.array([base_price_map[c] for c in cat])
        unit_price = np.round(base_prices * rng.lognormal(mean=0.0, sigma=0.35, size=n), 2)
        quantity = rng.integers(1, 6, size=n)
        discount_pct = rng.choice([0.0, 0.05, 0.10, 0.15, 0.25], size=n, p=[0.5, 0.2, 0.15, 0.1, 0.05])
        gross_revenue = np.round(unit_price * quantity * (1 - discount_pct), 2)
        shipping_cost = np.round(np.where(gross_revenue > 150, 0.0, rng.uniform(4.5, 18.0, size=n)), 2)
        profit_margin = rng.uniform(0.18, 0.45, size=n)
        profit = np.round(gross_revenue * profit_margin - shipping_cost * 0.4, 2)
        customer_rating = np.round(np.clip(rng.normal(4.3, 0.65, size=n), 1.0, 5.0), 1).astype(object)

        # Introduce realistic missing values for the profiler & heatmap
        rating_null_idx = rng.choice(n, size=int(n * 0.12), replace=False)
        customer_rating[rating_null_idx] = np.nan

        region = rng.choice(regions, size=n, p=[0.44, 0.28, 0.18, 0.10]).astype(object)
        region[rng.choice(n, size=32, replace=False)] = np.nan

        df = pd.DataFrame(
            {
                "order_id": [f"ORD-{100000 + i}" for i in range(n)],
                "order_date": pd.to_datetime(order_dates),
                "category": cat,
                "region": region,
                "acquisition_channel": rng.choice(channels, size=n),
                "order_status": rng.choice(statuses, size=n),
                "quantity": quantity,
                "unit_price": unit_price,
                "discount_pct": discount_pct,
                "shipping_cost": shipping_cost,
                "revenue": gross_revenue,
                "profit": profit,
                "customer_rating": pd.to_numeric(customer_rating, errors="coerce"),
            }
        ).sort_values("order_date", ignore_index=True)

        # Add a handful of duplicate rows to demonstrate duplicate detection
        df = pd.concat([df, df.iloc[[12, 48, 105]]], ignore_index=True)
        approx_bytes = int(df.memory_usage(deep=True).sum())
        return df, DatasetInfo(
            name="ecommerce_orders_sample.csv",
            source_type="Sample CSV",
            file_size_bytes=approx_bytes,
            delimiter=",",
            encoding="utf-8",
        )

    if sample_name == "Tech Compensation Survey (1,000 rows)":
        n = 1000
        roles = np.array(["Data Engineer", "ML Engineer", "Backend Engineer", "Frontend Engineer", "Data Analyst"])
        levels = np.array(["Junior", "Mid", "Senior", "Staff"])
        work_modes = np.array(["Remote", "Hybrid", "Onsite"])
        countries = np.array(["United States", "Canada", "United Kingdom", "Germany", "India", "Brazil"])

        level = rng.choice(levels, size=n, p=[0.18, 0.36, 0.34, 0.12])
        exp_map = {"Junior": (0.5, 2.5), "Mid": (2.5, 6.0), "Senior": (5.5, 11.0), "Staff": (9.0, 18.0)}
        years_exp = np.round([rng.uniform(*exp_map[lv]) for lv in level], 1)

        role = rng.choice(roles, size=n, p=[0.24, 0.22, 0.24, 0.16, 0.14])
        country = rng.choice(countries, size=n, p=[0.46, 0.12, 0.14, 0.12, 0.10, 0.06])
        country_mult = {
            "United States": 1.0,
            "Canada": 0.78,
            "United Kingdom": 0.76,
            "Germany": 0.74,
            "India": 0.42,
            "Brazil": 0.45,
        }
        level_base = {"Junior": 88000, "Mid": 125000, "Senior": 168000, "Staff": 215000}
        role_bonus = {
            "ML Engineer": 1.12,
            "Data Engineer": 1.05,
            "Backend Engineer": 1.04,
            "Frontend Engineer": 0.96,
            "Data Analyst": 0.84,
        }

        base_salary = np.array(
            [
                level_base[lv] * country_mult[ct] * role_bonus[rl] * rng.normal(1.0, 0.12)
                for lv, ct, rl in zip(level, country, role)
            ]
        )
        base_salary = np.round(np.clip(base_salary, 28000, 380000), -2)
        annual_bonus = np.round(base_salary * rng.uniform(0.03, 0.22, size=n), -2).astype(object)
        annual_bonus[rng.choice(n, size=90, replace=False)] = np.nan
        equity_grant = np.round(
            np.where(np.isin(level, ["Senior", "Staff"]), base_salary * rng.uniform(0.1, 0.45, size=n), base_salary * rng.uniform(0.0, 0.15, size=n)),
            -2,
        )
        annual_bonus_numeric = pd.to_numeric(annual_bonus, errors="coerce")
        total_comp = np.round(
            base_salary + np.nan_to_num(annual_bonus_numeric, nan=0.0) + equity_grant,
            -2,
        )
        satisfaction = np.round(np.clip(rng.normal(3.9, 0.75, size=n), 1.0, 5.0), 1).astype(object)
        satisfaction[rng.choice(n, size=65, replace=False)] = np.nan

        df = pd.DataFrame(
            {
                "respondent_id": np.arange(1, n + 1),
                "survey_date": pd.to_datetime(rng.choice(pd.date_range("2025-03-01", periods=180, freq="D"), size=n)),
                "role": role,
                "seniority": level,
                "country": country,
                "work_mode": rng.choice(work_modes, size=n, p=[0.48, 0.36, 0.16]),
                "years_experience": years_exp,
                "base_salary_usd": base_salary,
                "annual_bonus_usd": pd.to_numeric(annual_bonus, errors="coerce"),
                "equity_annual_usd": equity_grant,
                "total_comp_usd": total_comp,
                "job_satisfaction": pd.to_numeric(satisfaction, errors="coerce"),
            }
        )
        approx_bytes = int(df.memory_usage(deep=True).sum())
        return df, DatasetInfo(
            name="tech_compensation_sample.parquet",
            source_type="Sample Parquet",
            file_size_bytes=approx_bytes,
        )

    raise ValueError(f"Unknown sample dataset: {sample_name}")
