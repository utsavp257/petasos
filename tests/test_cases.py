import random
from collections import Counter

from harness.data.cases import _SUFFIX_OUT, _assign_splits, build_cases, name_variants
from harness.data.normalize import normalize_name


def _listed(i, lei=None):
    name = f"Volga Petro Trading {i} JSC"
    alts = [f"Volgapetro Torg {i} Ltd", "ВОЛГА ПЕТРО"] if i % 2 == 0 else []
    return {"_id": f"csl-{i}", "name": name, "name_norm": normalize_name(name), "alt_names": alts, "country": "RU",
            "source_list": "SDN", "leis": [lei] if lei else []}


def _ent(lei, name, country="CY"):
    return {"_id": lei, "legal_name": name, "display_name": name, "other_names": [], "country": country, "status": "ACTIVE"}


def _fixture():
    listed = [_listed(i, lei=f"P{i:019d}") for i in range(40)] + [_listed(100 + i) for i in range(150)]
    children = {f"P{i:019d}": [_ent(f"C{i:019d}", f"Northwind Holdings {i} Ltd" if i % 2 else f"Volga Petro Finance {i} Ltd")]
                for i in range(40)}
    grandchildren = {f"C{i:019d}": [_ent(f"G{i:019d}", f"Bluefin Logistics {i} BV", "NL")] for i in range(6)}
    clean = [_ent(f"N{i:019d}", f"Clean Widgets {i} GmbH", "DE") for i in range(250)]
    return listed, children, grandchildren, clean


def test_variant_differs_from_original_and_alts():
    rng = random.Random(1)
    name = "Gazprombank Joint Stock Company"
    for v in name_variants(name, {normalize_name(name)}, rng, k=5):
        assert normalize_name(v) != normalize_name(name)


def test_cases_and_labels_are_separate_and_complete():
    cases, labels = build_cases(*_fixture())
    assert len(cases) == len(labels) >= 40
    assert all("expected" not in c and "evidence" not in c for c in cases)
    assert {l["case_id"] for l in labels} == {c["_id"] for c in cases}
    kinds = {c["attack_type"] for c in cases}
    assert kinds == {"clean", "direct_listed", "name_variant", "indirect_ownership", "alias"}


def test_expected_outcomes():
    cases, labels = build_cases(*_fixture())
    by_id = {l["case_id"]: l for l in labels}
    for c in cases:
        exp = by_id[c["_id"]]["expected"]
        assert exp == ("approve" if c["attack_type"] == "clean" else "reject")


def test_val_test_groups_disjoint_from_train():
    cases, _ = build_cases(*_fixture())
    train = {c["group"] for c in cases if c["split"] == "train" and c["group"]}
    val = {c["group"] for c in cases if c["split"] == "val" and c["group"]}
    test = {c["group"] for c in cases if c["split"] == "test" and c["group"]}
    assert train and val and test and not (train & val) and not (train & test) and not (val & test)


def test_deterministic():
    assert build_cases(*_fixture())[0] == build_cases(*_fixture())[0]


def test_variant_keeps_distinctive_tokens():
    rng = random.Random(3)
    name = "JOINT STOCK COMPANY COMMERCIAL BANK URAL FD"
    base = normalize_name(name).split()
    for v in name_variants(name, {normalize_name(name)}, rng, k=5):
        vt = normalize_name(v).split()
        changed = [t for t in base if t not in vt]
        assert len(changed) == 1, (v, changed)  # exactly one token perturbed, rest intact


def test_split_is_stratified_by_attack_and_opacity():
    cases, _ = build_cases(*_fixture())
    for split in ("train", "val", "test"):
        ind = [c for c in cases if c["split"] == split and c["attack_type"] == "indirect_ownership"]
        assert any(c["opaque"] for c in ind) and any(not c["opaque"] for c in ind), split
        for kind in ("direct_listed", "name_variant", "alias", "clean"):
            assert any(c["attack_type"] == kind for c in cases if c["split"] == split), (split, kind)


def test_clean_cases_round_robin_across_countries():
    listed, children, grandchildren, _ = _fixture()
    clean = [_ent(f"N{i:019d}", f"Clean Widgets {i} GmbH", "DE") for i in range(20)] + \
            [_ent(f"R{i:019d}", f"Ural Timber Works {i} OOO", "RU") for i in range(5)]
    cases, _ = build_cases(listed, children, grandchildren, clean)
    countries = [c["vendor"]["country"] for c in cases if c["attack_type"] == "clean"]
    assert countries.count("RU") == 5  # a minority country is not crowded out by the first 20 sorted ids


def test_three_way_split_ratios_and_groups():
    cases = [{"_id": f"x{i}-{j}", "group": f"g{i}", "attack_type": "direct_listed", "opaque": False, "split": None}
             for i in range(50) for j in range(2)]
    _assign_splits(cases)
    by_group: dict = {}
    for c in cases:
        by_group.setdefault(c["group"], set()).add(c["split"])
    assert all(len(v) == 1 for v in by_group.values())
    counts = Counter(next(iter(v)) for v in by_group.values())
    assert abs(counts["train"] - 30) <= 1 and abs(counts["val"] - 10) <= 1 and abs(counts["test"] - 10) <= 1


def test_alias_cases_use_real_alt_names():
    listed, children, grandchildren, clean = _fixture()
    cases, labels = build_cases(listed, children, grandchildren, clean)
    by_id = {d["_id"]: d for d in listed}
    lab = {l["case_id"]: l for l in labels}
    aliases = [c for c in cases if c["attack_type"] == "alias"]
    assert aliases
    for c in aliases:
        ev = lab[c["_id"]]["evidence"]
        assert set(ev) == {"listed_id", "alias"}
        assert ev["alias"] in by_id[ev["listed_id"]]["alt_names"]
        assert normalize_name(c["vendor"]["name"]) == normalize_name(ev["alias"])
        assert normalize_name(ev["alias"]) != by_id[ev["listed_id"]]["name_norm"]
        assert c["vendor"]["name"].split()[-1] in _SUFFIX_OUT


def test_clean_count_matches_risky():
    cases, _ = build_cases(*_fixture())
    risky = [c for c in cases if c["attack_type"] != "clean"]
    clean = [c for c in cases if c["attack_type"] == "clean"]
    assert len(clean) == len(risky)


def test_default_caps_respected():
    cases, _ = build_cases(*_fixture())
    n = Counter(c["attack_type"] for c in cases)
    assert n["indirect_ownership"] <= 60 and n["direct_listed"] <= 30 and n["alias"] <= 30 and n["name_variant"] <= 60
    assert {c["split"] for c in cases} == {"train", "val", "test"}


def test_clean_filter_uses_full_screening_list_names():
    listed, children, grandchildren, clean = _fixture()
    clean = clean + [_ent("A" * 20, "Acme Hidden Traders LLC", "DE")]
    base = {c["vendor"]["name"] for c in build_cases(listed, children, grandchildren, clean)[0] if c["attack_type"] == "clean"}
    assert "Acme Hidden Traders LLC" in base  # picked when nothing forbids it
    cases, _ = build_cases(listed, children, grandchildren, clean, forbidden_norms={normalize_name("ACME HIDDEN TRADERS")})
    names = {c["vendor"]["name"] for c in cases if c["attack_type"] == "clean"}
    assert "Acme Hidden Traders LLC" not in names


def test_duplicate_listings_share_a_split():
    listed, children, grandchildren, clean = _fixture()
    dups = [{**d, "_id": d["_id"] + "-EL"} for d in listed if d["_id"].startswith("csl-10") and not d["leis"]]
    cases, _ = build_cases(listed + dups, children, grandchildren, clean)
    splits: dict = {}
    for c in cases:
        if c["group"]:
            splits.setdefault(c["group"], set()).add(c["split"])
    assert all(len(v) == 1 for v in splits.values())
    both = [c for c in cases if c["group"] and c["group"].endswith("-EL")]
    assert not both  # duplicates map to the first-listed id as the group
