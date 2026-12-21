"""Tests for agent tools — pure functions, no API calls."""
import pytest
from tools.registry import calculator, datetime_tool, json_formatter, unit_converter


def test_calculator_basic():
    assert calculator.invoke("2 + 2") == "4"
    assert calculator.invoke("sqrt(144)") == "12.0"
    assert calculator.invoke("2 ** 10") == "1024"


def test_calculator_invalid():
    result = calculator.invoke("import os")
    assert "Error" in result


def test_calculator_pi():
    result = calculator.invoke("round(pi, 4)")
    assert result == "3.1416"


def test_datetime_now():
    r = datetime_tool.invoke("now")
    assert "UTC" in r
    assert "2026" in r or "2025" in r  # current year


def test_datetime_since():
    r = datetime_tool.invoke("days since 2024-01-01")
    assert "days since 2024-01-01" in r
    days = int(r.split()[0])
    assert days > 300  # at least 300 days have passed since Jan 2024


def test_datetime_until():
    r = datetime_tool.invoke("days until 2027-01-01")
    assert "days until 2027-01-01" in r


def test_json_formatter_valid():
    r = json_formatter.invoke('{"name":"Akshansh","age":18}')
    assert '"name"' in r
    assert '"Akshansh"' in r


def test_json_formatter_invalid():
    r = json_formatter.invoke("{not valid json}")
    assert "Invalid JSON" in r


def test_unit_converter_km_to_miles():
    r = unit_converter.invoke("100 km to miles")
    assert "62" in r  # 100 km ≈ 62.14 miles


def test_unit_converter_celsius_to_fahrenheit():
    r = unit_converter.invoke("100 celsius to fahrenheit")
    assert "212" in r  # 100°C = 212°F


def test_unit_converter_unsupported():
    r = unit_converter.invoke("5 parsecs to cubits")
    assert "Unsupported" in r
