from vsl_core.conformance.suite import run_conformance_suite
from vsl_strands import StrandsAdapter


def test_conformance_suite_passes():
    failures = run_conformance_suite(StrandsAdapter())
    assert failures == [], "\n".join(failures)
