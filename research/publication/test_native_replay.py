"""Reject changes to selected factor bytes, reported effects and eligibility lists."""
from copy import deepcopy
import pytest
import native_analysis as study
import native_endpoint_check as verifier
import native_opportunity_analysis as opportunity


@pytest.fixture(autouse=True)
def publication_dir(monkeypatch):
    monkeypatch.chdir(study.Path(__file__).resolve().parent)


def test_corrupt_weight_record(monkeypatch):
    original=study.load
    name="native_small"
    sample=original(name)
    k="9011/4/weights"
    data=sample["rows"][k]
    sample["rows"][k]=("A" if data[0]!="A" else "B")+data[1:]
    monkeypatch.setattr(study,"load",lambda n:sample if n==name else original(n))
    monkeypatch.setattr(study,"save",lambda *a:pytest.fail("accepted altered weights"))
    with pytest.raises(AssertionError):
        study.analyze(name)


@pytest.mark.parametrize("field",["effect","factor","winner"])
def test_reject_altered_witness(monkeypatch,field):
    original=verifier.load
    name="native_witness_small"
    sample=original(name)
    w=sample["rows"]["9222/4"][0]
    if field=="effect":
        w["moments"][0]=deepcopy(w["moments"][1])
    elif field=="factor":
        w["output_row"][0]+=1
    else:
        w["top"][0][0]+=1
    monkeypatch.setattr(verifier,"load",lambda n:sample if n==name else original(n))
    monkeypatch.setattr(verifier,"save",lambda *a:pytest.fail("accepted altered witness"))
    with pytest.raises(AssertionError):
        verifier.main("small",True)


def test_frozen_opportunities_recomputed(monkeypatch):
    name="native_opportunity_large"
    record=study.load(name)
    record["rows"]["indexes"].append(2304)
    monkeypatch.setattr(opportunity,"load",lambda n:record if n==name else study.load(n))
    monkeypatch.setattr(opportunity,"save",lambda *a:pytest.fail("accepted altered list"))
    with pytest.raises(AssertionError):
        opportunity.main()
