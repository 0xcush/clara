"""Decimal commas in Spanish and Portuguese, read by `numbers`."""

from clara_train.numerals import numbers


def test_comma_is_the_decimal_separator():
    assert numbers("0,087") == ["0.087"]
    assert numbers("-0,2901379") == ["-0.2901379"]


def test_lone_three_digit_group_is_a_decimal():
    # Ambiguous with thousands. A lone group of three is a decimal, as es/pt writes it;
    # the gold sets never use a comma for thousands.
    assert numbers("71,378 años") == ["71.378"]


def test_thousands_groups_and_list_separator():
    assert numbers("1,234,567") == ["1234567"]
    assert numbers("12.345,6") == ["12345.6"]
    assert numbers("3, 4") == ["3", "4"]


def test_point_decimal_is_unchanged():
    assert numbers("1.234") == ["1.234"]
    assert numbers("0.087") == ["0.087"]
    assert numbers("1,234.57") == ["1", "234.57"]
