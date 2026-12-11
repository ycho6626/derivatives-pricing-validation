"""Every validation check meets its stated tolerance; python -m pricing prints the table."""

import pytest

from pricing.validation import CHECKS


@pytest.mark.parametrize('checks', CHECKS, ids=lambda checks: checks.__name__)
def test_checks_pass(checks):
    results = checks()
    assert results
    assert [check for check in results if not check.passed] == []
