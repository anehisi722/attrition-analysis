import pandas as pd

# The only attrition values the metrics treat as known. Anything else
# (blank, typo) is left out so it cannot be miscounted as "stayed".
KNOWN_ATTRITION = ["Yes", "No"]


def known_attrition_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only employees whose attrition is recorded as "Yes" or "No"."""
    return df[df["attrition"].isin(KNOWN_ATTRITION)]


def attrition_rate(df: pd.DataFrame) -> float:
    known = known_attrition_only(df)
    if len(known) == 0:
        return 0.0
    leavers = known[known["attrition"] == "Yes"]
    return round((len(leavers) / len(known)) * 100, 2)


def attrition_by_department(df: pd.DataFrame) -> pd.DataFrame:
    grouped = known_attrition_only(df).groupby("department").agg(
        employees=("attrition", "size"),
        leavers=("attrition", lambda s: (s == "Yes").sum()),
    )
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    return grouped.sort_values("attrition_rate", ascending=False).reset_index()


def attrition_by_overtime(df: pd.DataFrame) -> pd.DataFrame:
    grouped = known_attrition_only(df).groupby("overtime").agg(
        employees=("attrition", "size"),
        leavers=("attrition", lambda s: (s == "Yes").sum()),
    )
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    return grouped.reset_index()


def average_income_by_attrition(df: pd.DataFrame) -> pd.DataFrame:
    return (
        known_attrition_only(df)
        .groupby("attrition")["monthly_income"]
        .mean()
        .round(2)
        .reset_index(name="avg_monthly_income")
    )


def satisfaction_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        known_attrition_only(df)
        .groupby("job_satisfaction")
        .agg(employees=("attrition", "size"), leavers=("attrition", lambda s: (s == "Yes").sum()))
        .reset_index()
    )
    # Attrition rate = share of employees at this satisfaction level who left.
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    return grouped.sort_values("job_satisfaction")
