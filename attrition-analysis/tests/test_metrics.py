import pandas as pd
import pytest
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "employee_id": [1, 2, 3, 4, 5, 6],
        "department":  ["Sales", "Sales", "HR", "HR", "IT", "IT"],
        "overtime":    ["Yes",   "No",    "Yes", "No", "Yes", "No"],
        "monthly_income":    [4000, 6000, 5000, 7000, 3000, 8000],
        "job_satisfaction":  [1,    4,    2,    3,    1,    4],
        "attrition":         ["Yes","No", "Yes","No", "Yes","No"],
    })


# ---------------------------------------------------------------------------
# attrition_rate
# ---------------------------------------------------------------------------

def test_attrition_rate_half():
    df = pd.DataFrame({
        "employee_id": [1, 2, 3, 4],
        "attrition": ["Yes", "No", "No", "Yes"],
    })
    assert attrition_rate(df) == 50.0


def test_attrition_rate_all_left():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


def test_attrition_rate_none_left():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------

def test_attrition_by_department_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_correct_values(sample_df):
    result = attrition_by_department(sample_df)
    # Each department has 2 employees, 1 leaver → 50%
    for dept in ["Sales", "HR", "IT"]:
        row = result[result["department"] == dept].iloc[0]
        assert row["employees"] == 2
        assert row["leavers"] == 1
        assert row["attrition_rate"] == 50.0


def test_attrition_by_department_sorted_descending():
    df = pd.DataFrame({
        "employee_id": [1, 2, 3, 4, 5],
        "department":  ["Sales", "Sales", "HR", "HR", "HR"],
        "attrition":   ["Yes",   "Yes",  "Yes", "No",  "No"],
    })
    result = attrition_by_department(df)
    rates = list(result["attrition_rate"])
    assert rates == sorted(rates, reverse=True)


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_columns(sample_df):
    result = attrition_by_overtime(sample_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_correct_rates(sample_df):
    result = attrition_by_overtime(sample_df)
    # sample_df: all Yes workers left (100%), no No workers left (0%)
    yes_row = result[result["overtime"] == "Yes"].iloc[0]
    no_row  = result[result["overtime"] == "No"].iloc[0]
    assert yes_row["attrition_rate"] == 100.0
    assert no_row["attrition_rate"] == 0.0


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------

def test_average_income_by_attrition_columns(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


def test_average_income_by_attrition_correct_values(sample_df):
    result = average_income_by_attrition(sample_df)
    # Leavers (1,3,5): 4000+5000+3000 / 3 = 4000.0
    # Stayers (2,4,6): 6000+7000+8000 / 3 = 7000.0
    yes_avg = result[result["attrition"] == "Yes"]["avg_monthly_income"].iloc[0]
    no_avg  = result[result["attrition"] == "No"]["avg_monthly_income"].iloc[0]
    assert yes_avg == 4000.0
    assert no_avg  == 7000.0


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------

def test_satisfaction_summary_columns(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_rate_is_per_group_not_share_of_total_leavers(sample_df):
    result = satisfaction_summary(sample_df)
    # Score 1: employees 1 and 5, both left → 2/2 = 100%
    score1 = result[result["job_satisfaction"] == 1].iloc[0]
    assert score1["total_employees"] == 2
    assert score1["leavers"] == 2
    assert score1["attrition_rate"] == 100.0
    # Score 4: employees 2 and 6, neither left → 0/2 = 0%
    score4 = result[result["job_satisfaction"] == 4].iloc[0]
    assert score4["total_employees"] == 2
    assert score4["leavers"] == 0
    assert score4["attrition_rate"] == 0.0


def test_satisfaction_summary_sorted_by_score(sample_df):
    result = satisfaction_summary(sample_df)
    scores = list(result["job_satisfaction"])
    assert scores == sorted(scores)
