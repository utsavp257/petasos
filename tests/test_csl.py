import csv

from harness.data.csl import RISK_LISTS, load_csl, parse_csl_row

ROW = {"_id": "30882", "source": "Non-SDN Chinese Military-Industrial Complex Companies List (CMIC) - Treasury Department",
       "type": "Entity", "programs": "CMIC-EO13959", "name": "China Telecom Corporation Limited",
       "addresses": "31 Jinrong Street, Beijing, 100033, CN; Hong Kong, HK", "alt_names": "CHINA TELECOM; CHINA TELECOM CORP LTD",
       "remarks": "", "ids": "Legal Entity Number, 5493001Q6RZ4XQJEXX91, CN"}


def test_parses_entity_row():
    d = parse_csl_row(ROW)
    assert d["_id"] == "csl-CMIC-30882"
    assert d["source_list"] == "CMIC"
    assert d["alt_names"] == ["CHINA TELECOM", "CHINA TELECOM CORP LTD"]
    assert d["country"] == "CN"
    assert d["addresses"] == ["31 Jinrong Street, Beijing, 100033, CN", "Hong Kong, HK"]
    assert d["programs"] == ["CMIC-EO13959"]
    assert d["leis"] == ["5493001Q6RZ4XQJEXX91"]
    assert d["name_norm"] == "CHINA TELECOM"


def test_skips_individuals_vessels_aircraft():
    for t in ("Individual", "Vessel", "Aircraft"):
        assert parse_csl_row(dict(ROW, type=t)) is None


def test_keeps_blank_type_entity_list_rows():
    assert parse_csl_row(dict(ROW, type="", source="Entity List (EL) - Bureau of Industry and Security"))["source_list"] == "EL"


def test_country_none_when_no_code():
    assert parse_csl_row(dict(ROW, addresses="Moscow"))["country"] is None


def test_same_row_id_on_two_lists_gets_distinct_ids():
    a = parse_csl_row(dict(ROW, source="Specially Designated Nationals (SDN) - Treasury Department"))
    b = parse_csl_row(dict(ROW, source="Sectoral Sanctions Identifications List (SSI) - Treasury Department"))
    assert a["_id"] != b["_id"]


def test_keeps_entity_type():
    assert parse_csl_row(ROW)["type"] == "Entity"
    assert parse_csl_row(dict(ROW, type=""))["type"] == ""


class _Coll:
    def __init__(self):
        self.docs = []

    def drop(self):
        self.docs = []

    def insert_many(self, docs):
        self.docs += docs

    def create_index(self, *a, **k):
        pass


class _Db:
    screening_list = _Coll()


def test_load_csl_risk_lists_only(tmp_path):
    srcs = {"SDN": "Specially Designated Nationals (SDN) - Treasury Department",
            "EL": "Entity List (EL) - Bureau of Industry and Security",
            "SSI": "Sectoral Sanctions Identifications List (SSI) - Treasury Department"}
    path = tmp_path / "csl.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ROW))
        w.writeheader()
        for i, s in enumerate(srcs.values()):
            w.writerow(dict(ROW, _id=str(i), source=s))
    db = _Db()
    assert load_csl(db, str(path)) == 2
    assert {d["source_list"] for d in db.screening_list.docs} == {"SDN", "EL"} == RISK_LISTS
