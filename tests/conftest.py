import pytest

from symmetrystem import reconstruction


@pytest.fixture(autouse=True)
def _fresh_model_cache():
    """Tests swap in fake models under the default paths; don't let one test's model leak."""
    reconstruction._load_model.cache_clear()
    yield
    reconstruction._load_model.cache_clear()
