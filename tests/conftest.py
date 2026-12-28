import pytest


@pytest.fixture(scope="session")
def bundle():
    """Both recipes trained on the real reviews, with made-up metrics to keep the tests quick."""
    from restaurant_sentiment.train import fit_bundle

    return {**fit_bundle(), "metrics": {"reviews": 995}}
