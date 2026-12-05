import time

from pymongo.operations import SearchIndexModel

SCREENING_INDEX = {"name": "screening_names", "definition": {"mappings": {"dynamic": False, "fields": {
    "name": {"type": "string"}, "alt_names": {"type": "string"}, "country": {"type": "token"}}}}}
ENTITY_INDEX = {"name": "entity_names", "definition": {"mappings": {"dynamic": False, "fields": {
    "legal_name": {"type": "string"}, "display_name": {"type": "string"}, "other_names": {"type": "string"},
    "country": {"type": "token"}}}}}


def ensure_search_index(collection, model: dict, timeout_s: int = 180) -> None:
    existing = {i["name"]: i for i in collection.list_search_indexes()}
    cur = existing.get(model["name"])
    if cur is not None and cur.get("latestDefinition") == model["definition"]:
        pass  # already as wanted
    elif cur is not None and model.get("type") != "vectorSearch":
        collection.update_search_index(model["name"], model["definition"])
    else:  # new, or a changed vector index (atlas-local cannot update those in place): (re)create
        if cur is not None:
            collection.drop_search_index(model["name"])
            while next(iter(collection.list_search_indexes(model["name"])), None):
                time.sleep(2)
        collection.create_search_index(SearchIndexModel(definition=model["definition"], name=model["name"],
                                                         type=model.get("type", "search")))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        idx = next(iter(collection.list_search_indexes(model["name"])), None)
        if idx and idx.get("queryable"):
            return
        time.sleep(3)
    raise TimeoutError(f"search index {model['name']} not queryable after {timeout_s}s")
def genome_vector_index(dims: int) -> dict:
    return {"name": "genome_vectors", "type": "vectorSearch", "definition": {"fields": [
        {"type": "vector", "path": "embedding", "numDimensions": dims, "similarity": "cosine"},
        {"type": "filter", "path": "status"}]}}
