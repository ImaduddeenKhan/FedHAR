import pytest

from fedhar.data import demo_dataset


@pytest.fixture
def dataset():
    return demo_dataset()
