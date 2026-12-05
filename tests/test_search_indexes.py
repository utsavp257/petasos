from harness.data.search_indexes import ensure_search_index, genome_vector_index


class _Coll:
    def __init__(self, existing): self.existing, self.calls = existing, []
    def list_search_indexes(self, name=None):
        return [dict(i, queryable=True) for i in self.existing if name in (None, i["name"])]
    def update_search_index(self, name, d): self.calls.append(("update", name))
    def drop_search_index(self, name):
        self.calls.append(("drop", name)); self.existing = [i for i in self.existing if i["name"] != name]
    def create_search_index(self, m):
        self.calls.append(("create", m.document["name"])); self.existing.append(dict(m.document, latestDefinition=m.document["definition"]))


def test_existing_identical_index_is_left_alone():
    m = genome_vector_index(768)
    c = _Coll([{"name": m["name"], "type": "vectorSearch", "latestDefinition": m["definition"]}])
    ensure_search_index(c, m)
    assert c.calls == []


def test_changed_vector_index_is_recreated_not_updated():
    # atlas-local rejects update_search_index on a vectorSearch index ('"mappings" is required')
    old, new = genome_vector_index(1024), genome_vector_index(768)
    c = _Coll([{"name": old["name"], "type": "vectorSearch", "latestDefinition": old["definition"]}])
    ensure_search_index(c, new)
    assert c.calls == [("drop", "genome_vectors"), ("create", "genome_vectors")]
