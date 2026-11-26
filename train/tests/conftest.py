import pytest

from rankd_train.data import SyntheticConfig, generate_synthetic


@pytest.fixture(scope="session")
def small():
    return generate_synthetic(SyntheticConfig.small(seed=3))
