"""Tests for the attrition metrics.

Expected numbers are worked out by hand (or with a separate tool) rather than
copied from the code's own output, so a wrong formula makes a test fail.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"
RATE_COLUMNS = ["employees", "leavers", "attrition_rate"]


# ---------------------------------------------------------------------------
# Shared test data
# ---------------------------------------------------------------------------


@pytest.fixture
def small_df():
    """Eight employees, small enough to check every number by hand.

    Sales:   4 employees, 3 left -> 75%
    HR:      2 employees, 1 left -> 50%
    Finance: 2 employees, 0 left ->  0%
    Overall: 8 employees, 4 left -> 50%
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "department": ["Sales", "Sales", "Sales", "Sales", "HR", "HR", "Finance", "Finance"],
            "overtime": ["Yes", "Yes", "Yes", "No", "Yes", "No", "No", "No"],
            "job_satisfaction": [1, 2, 2, 4, 1, 3, 3, 4],
            "monthly_income": [3000, 4000, 5000, 8000, 3500, 6000, 7000, 9000],
            "attrition": ["Yes", "Yes", "Yes", "No", "Yes", "No", "No", "No"],
        }
    )


@pytest.fixture
def real_df():
    """The project's actual employee dataset, after cleaning."""
    return clean_employee_data(load_employee_data(DATA_PATH))


def as_dict(result, key):
    """Turn a grouped result into {group: (employees, leavers, rate)} for easy comparison."""
    return {
        row[key]: (row["employees"], row["leavers"], row["attrition_rate"])
        for _, row in result.iterrows()
    }


# ---------------------------------------------------------------------------
# attrition_rate
# ---------------------------------------------------------------------------


def test_attrition_rate_returns_expected_percent(small_df):
    assert attrition_rate(small_df) == 50.0


def test_attrition_rate_is_zero_when_nobody_leaves(small_df):
    small_df["attrition"] = "No"
    assert attrition_rate(small_df) == 0.0


def test_attrition_rate_is_100_when_everyone_leaves(small_df):
    small_df["attrition"] = "Yes"
    assert attrition_rate(small_df) == 100.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_handles_empty_data():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_ignores_unknown_attrition_values():
    # 2 known leavers out of 4 known employees = 50%; the blank row should not count.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5],
            "department": ["Sales"] * 5,
            "overtime": ["No"] * 5,
            "job_satisfaction": [3] * 5,
            "monthly_income": [5000] * 5,
            "age": [30] * 5,
            "travel_frequency": ["Rarely"] * 5,
            "years_at_company": [2] * 5,
            "attrition": ["Yes", "Yes", "No", "No", None],
        }
    )
    assert attrition_rate(clean_employee_data(df)) == 50.0


@pytest.mark.parametrize(
    "breakdown",
    [attrition_by_department, attrition_by_overtime, satisfaction_summary],
)
def test_breakdowns_leave_out_unknown_attrition(small_df, breakdown):
    # One blank attrition value: that employee should not appear in any breakdown.
    small_df.loc[0, "attrition"] = None
    result = breakdown(small_df)
    assert result["employees"].sum() == 7
    assert result["leavers"].sum() == 3


def test_average_income_leaves_out_unknown_attrition(small_df):
    small_df.loc[0, "attrition"] = None
    result = average_income_by_attrition(small_df)
    assert sorted(result["attrition"]) == ["No", "Yes"]


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------


def test_attrition_by_department_returns_expected_columns(small_df):
    result = attrition_by_department(small_df)
    assert list(result.columns) == ["department"] + RATE_COLUMNS


def test_attrition_by_department_values(small_df):
    result = as_dict(attrition_by_department(small_df), "department")
    assert result == {
        "Sales": (4, 3, 75.0),
        "HR": (2, 1, 50.0),
        "Finance": (2, 0, 0.0),
    }


def test_attrition_by_department_sorted_highest_rate_first(small_df):
    result = attrition_by_department(small_df)
    assert list(result["department"]) == ["Sales", "HR", "Finance"]


def test_attrition_by_department_counts_rows_with_missing_id(small_df):
    small_df["employee_id"] = small_df["employee_id"].astype("float")
    small_df.loc[0, "employee_id"] = None
    result = attrition_by_department(small_df)
    assert result["employees"].sum() == len(small_df)


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------


def test_attrition_by_overtime_returns_expected_columns(small_df):
    result = attrition_by_overtime(small_df)
    assert list(result.columns) == ["overtime"] + RATE_COLUMNS


def test_attrition_by_overtime_values(small_df):
    # Overtime "Yes": 4 employees, all 4 left. Overtime "No": 4 employees, none left.
    result = as_dict(attrition_by_overtime(small_df), "overtime")
    assert result == {"Yes": (4, 4, 100.0), "No": (4, 0, 0.0)}


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------


def test_average_income_by_attrition_values(small_df):
    # Leavers:  3000 + 4000 + 5000 + 3500 = 15500 / 4 = 3875
    # Stayers:  8000 + 6000 + 7000 + 9000 = 30000 / 4 = 7500
    result = average_income_by_attrition(small_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    assert dict(zip(result["attrition"], result["avg_monthly_income"])) == {
        "Yes": 3875.0,
        "No": 7500.0,
    }


def test_average_income_rounds_to_two_decimals():
    df = pd.DataFrame({"attrition": ["Yes"] * 3, "monthly_income": [1000, 1000, 1001]})
    result = average_income_by_attrition(df)
    assert result["avg_monthly_income"].iloc[0] == 1000.33


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------


def test_satisfaction_summary_returns_expected_columns(small_df):
    result = satisfaction_summary(small_df)
    assert list(result.columns) == ["job_satisfaction"] + RATE_COLUMNS


def test_satisfaction_summary_rate_is_within_each_group(small_df):
    # Each rate is leavers / employees *at that score*, not a share of all leavers.
    result = as_dict(satisfaction_summary(small_df), "job_satisfaction")
    assert result == {
        1: (2, 2, 100.0),
        2: (2, 2, 100.0),
        3: (2, 0, 0.0),
        4: (2, 0, 0.0),
    }


def test_satisfaction_summary_sorted_by_score(small_df):
    result = satisfaction_summary(small_df.sample(frac=1, random_state=0))
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]


def test_satisfaction_summary_with_no_leavers_returns_zero_not_nan(small_df):
    small_df["attrition"] = "No"
    result = satisfaction_summary(small_df)
    assert list(result["attrition_rate"]) == [0.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# Consistency checks: every breakdown must add up to the company totals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "breakdown",
    [attrition_by_department, attrition_by_overtime, satisfaction_summary],
)
def test_breakdowns_add_up_to_company_totals(small_df, breakdown):
    result = breakdown(small_df)
    assert result["employees"].sum() == len(small_df)
    assert result["leavers"].sum() == (small_df["attrition"] == "Yes").sum()


@pytest.mark.parametrize(
    "breakdown",
    [attrition_by_department, attrition_by_overtime, satisfaction_summary],
)
def test_breakdown_rates_are_valid_percentages(small_df, breakdown):
    result = breakdown(small_df)
    assert result["attrition_rate"].between(0, 100).all()
    assert (result["leavers"] <= result["employees"]).all()


# ---------------------------------------------------------------------------
# Cleaning + metrics together
# ---------------------------------------------------------------------------


def test_messy_attrition_values_are_counted_after_cleaning(small_df):
    # Lower case and stray spaces should still count as leavers once cleaned.
    small_df["age"] = 30
    small_df["travel_frequency"] = "Rarely"
    small_df["years_at_company"] = 2
    small_df["attrition"] = [" yes", "YES", "Yes ", "no", "yes", "No", " NO", "no"]
    assert attrition_rate(clean_employee_data(small_df)) == 50.0


# ---------------------------------------------------------------------------
# Real dataset: results checked independently of pandas
# ---------------------------------------------------------------------------


def test_real_data_overall_attrition_rate(real_df):
    # 13 leavers out of 30 employees.
    assert len(real_df) == 30
    assert attrition_rate(real_df) == 43.33


def test_real_data_department_breakdown(real_df):
    result = as_dict(attrition_by_department(real_df), "department")
    assert result == {
        "Sales": (5, 3, 60.0),
        "Support": (5, 3, 60.0),
        "Operations": (5, 2, 40.0),
        "HR": (5, 2, 40.0),
        "IT": (5, 2, 40.0),
        "Finance": (5, 1, 20.0),
    }


def test_real_data_overtime_breakdown(real_df):
    result = as_dict(attrition_by_overtime(real_df), "overtime")
    assert result == {"Yes": (13, 13, 100.0), "No": (17, 0, 0.0)}


def test_real_data_average_income(real_df):
    # Leavers: 57,400 / 13 = 4,415.38. Stayers: 107,300 / 17 = 6,311.76.
    result = average_income_by_attrition(real_df)
    assert dict(zip(result["attrition"], result["avg_monthly_income"])) == {
        "Yes": 4415.38,
        "No": 6311.76,
    }


def test_real_data_satisfaction_breakdown(real_df):
    result = as_dict(satisfaction_summary(real_df), "job_satisfaction")
    assert result == {
        1: (2, 2, 100.0),
        2: (11, 11, 100.0),
        3: (9, 0, 0.0),
        4: (8, 0, 0.0),
    }
