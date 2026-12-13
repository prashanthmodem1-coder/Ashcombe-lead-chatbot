from src.data import AgencyData
from src.tools import PropertyTools, parse_budget, valid_email, valid_phone, valid_postcode


def test_budget_formats():
    assert parse_budget("£1.5m") == 1_500_000
    assert parse_budget("1,200,000") == 1_200_000
    assert parse_budget("1.2 million") == 1_200_000
    assert parse_budget("950k") == 950_000


def test_validation():
    assert valid_postcode("gu5 7aq")
    assert not valid_postcode("12")
    assert valid_phone("020 7946 0100")
    assert not valid_phone("123")
    assert valid_email("lead@example.com")
    assert not valid_email("not-an-email")


def test_nw3_8wg_available_new_build_matches():
    tools = PropertyTools(AgencyData())

    for postcode in ("NW3 8WG", "nw38wg", "NW38WG"):
        matches = tools.available_homes(postcode, "new_build", 1_000_000)
        names = [row["property_name"] for row in matches]
        assert "Apartment 1, Hollins Park" in names
        assert "Apartment 3, Hollins Park" in names
        assert "Townhouse 2, Hollins Park" not in names
