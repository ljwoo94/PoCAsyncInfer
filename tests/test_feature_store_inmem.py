from src.adapters.cache.inmem.feature_store_inmem import InMemoryFeatureStore
from src.domain.entities import PrefixFeatures


def test_feature_store_version_and_latest() -> None:
    store = InMemoryFeatureStore()

    v1 = store.next_version("r1")
    assert v1 == 1

    item = PrefixFeatures(robot_id="r1", version=v1, created_at_ns=1, payload={"x": 1})
    store.put(item)

    latest = store.get_latest("r1")
    assert latest is not None
    assert latest.version == 1

    v2 = store.next_version("r1")
    assert v2 == 2
