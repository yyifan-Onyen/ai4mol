import threading

import pytest
import requests

from ligand_opt import literature, studio
from ligand_opt.cli import execute, parser


class Response:
    def __init__(self, body, status=200):
        self.body = body
        self.status_code = status

    def json(self):
        return self.body


@pytest.mark.parametrize("identifier", ["P00520", "3K1K"])
def test_online_identity_only_returns_public_labels(monkeypatch, identifier):
    def get(url, *, timeout, allow_redirects, params=None):
        assert not allow_redirects
        if identifier == "P00520":
            assert url == "https://rest.uniprot.org/uniprotkb/P00520.json"
            assert params == {"fields": "accession,id,organism_name,organism_id"}
            return Response(
                {
                    "primaryAccession": identifier,
                    "uniProtkbId": "Example",
                    "organism": {"scientificName": "Fixture", "taxonId": 42},
                    "sequence": "PRIVATE",
                }
            )
        assert url == "https://data.rcsb.org/rest/v1/core/entry/3K1K" and params is None
        return Response({"rcsb_id": identifier, "struct": {"title": "Example"}, "other": "PRIVATE"})

    monkeypatch.setattr(literature.requests, "get", get)
    record = literature.public_identity(identifier)
    assert record["identifier"] == identifier and "Example" in str(record)
    assert "PRIVATE" not in str(record)
    monkeypatch.setattr(literature.requests, "get", lambda *a, **kw: Response({"rcsb_id": "1IEP"}))
    with pytest.raises(literature.CitationError, match="invalid_record"):
        literature.public_identity(identifier)


def test_doi_sources_compare_only_consistent_records(monkeypatch):
    def get(url, *, timeout, allow_redirects, params=None):
        assert not allow_redirects
        if url == "https://api.crossref.org/works/10.1000/test":
            assert params is None
            return Response(
                {"message": {"DOI": "10.1000/TEST", "title": ["Example"], "extra": "PRIVATE"}}
            )
        assert url == "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
        assert params["query"] == 'DOI:"10.1000/test" AND SRC:MED'
        assert "123" not in str(params)
        return Response(
            {
                "hitCount": 1,
                "resultList": {
                    "result": [
                        {
                            "source": "MED",
                            "id": "123",
                            "title": "Example",
                            "doi": "10.1000/test",
                            "abstract": "PRIVATE",
                        }
                    ]
                },
            }
        )

    monkeypatch.setattr(literature.requests, "get", get)
    base = literature.doi_citation("crossref", "10.1000/TeSt")
    assert base["doi"] == "10.1000/test" and "PRIVATE" not in str(base)
    for pmid, match in [("123", True), ("456", False), ("", None)]:
        other = literature.doi_citation("europe_pmc", "10.1000/test", pmid)
        assert other["match"] is match and "PRIVATE" not in str(other)
    monkeypatch.setattr(
        literature.requests,
        "get",
        lambda *a, **kw: Response({"message": {"DOI": "10.1000/wrong", "title": ["Example"]}}),
    )
    with pytest.raises(literature.CitationError, match="invalid_record"):
        literature.doi_citation("crossref", "10.1000/test")


@pytest.mark.parametrize(
    "value", ["10.1000/../other", "10.1000/a?b", "https://example.org", "10.1000/%2f"]
)
def test_invalid_doi_no_request(monkeypatch, value):
    monkeypatch.setattr(
        literature.requests, "get", lambda *a, **kw: pytest.fail("unexpected network")
    )
    with pytest.raises(literature.CitationError, match="invalid_doi"):
        literature.doi_citation("crossref", value)


@pytest.mark.parametrize("expected,match", [("", None), ("123", True), ("456", False)])
def test_primary_citation_projects_only_public_metadata(monkeypatch, expected, match):
    def get(url, *, timeout, allow_redirects):
        assert url == "https://data.rcsb.org/rest/v1/core/entry/3K1K"
        assert not allow_redirects
        return Response(
            {
                "rcsb_id": "3K1K",
                "rcsb_primary_citation": {
                    "title": " Test ",
                    "pdbx_database_id_PubMed": 123,
                    "other": "DO_NOT_PROJECT",
                },
            }
        )

    monkeypatch.setattr(literature.requests, "get", get)
    result = literature.pdb_publication("3K1K", expected)
    assert result["title"] == "Test" and result["pmid"] == "123"
    assert result["match"] is match
    assert "DO_NOT_PROJECT" not in str(result)


@pytest.mark.parametrize(
    "response,code",
    [
        (Response({}, 429), "rate_limited"),
        (Response({}, 302), "provider_error"),
        (Response({"rcsb_id": "1IEP"}), "invalid_record"),
        (
            Response({"rcsb_id": "3K1K", "rcsb_primary_citation": {"title": "  "}}),
            "citation_absent",
        ),
    ],
)
def test_primary_citation_rejects_invalid_source(monkeypatch, response, code):
    monkeypatch.setattr(literature.requests, "get", lambda *_a, **_kw: response)
    with pytest.raises(literature.CitationError, match=code):
        literature.pdb_publication("3K1K")
    with pytest.raises(literature.CitationError, match="invalid_record"):
        literature.pdb_publication("3K1K/other")


@pytest.mark.parametrize("provider", literature.PROVIDERS)
def test_citation_provider_only_receives_one_id(monkeypatch, provider):
    monkeypatch.setenv("S2_API_KEY", "fixture-token")

    def get(url, *, headers, params, timeout, allow_redirects):
        assert not allow_redirects
        if provider == "pubmed":
            assert url == literature.PUBMED and headers == {}
            assert params == {"db": "pubmed", "id": "123", "retmode": "json"}
            return Response({"result": {"123": {"uid": "123", "title": "Test", "pubdate": "2020"}}})
        assert url == literature.SCHOLAR + "123" and headers == {"x-api-key": "fixture-token"}
        return Response(
            {"paperId": "a" * 40, "title": "Test", "externalIds": {"PubMed": 123}, "year": 2020}
        )

    monkeypatch.setattr(literature.requests, "get", get)
    item = execute(parser().parse_args(["paper", provider, "123"]))
    assert item["pmid"] == "123" and item["title"] == "Test" and item["date"] == "2020"
    assert "fixture-token" not in str(item)


@pytest.mark.parametrize(
    "provider,pmid",
    [("external", "123"), ("pubmed", "0"), ("pubmed", "1&x=2"), ("semantic-scholar", "1234567890")],
)
def test_rejects_non_publication_parameters(provider, pmid, monkeypatch):
    monkeypatch.setattr(
        literature.requests, "get", lambda *_a, **_k: pytest.fail("network request")
    )
    with pytest.raises(literature.CitationError, match="invalid_pmid"):
        literature.lookup_citation(provider, pmid)


@pytest.mark.parametrize(
    "status,body,error",
    [
        (429, {}, "rate_limited"),
        (404, {}, "not_found"),
        (302, {}, "provider_error"),
        (200, {"result": {"123": {"uid": "987", "title": "Wrong"}}}, "invalid_record"),
        (200, {"result": {"123": {"error": "unknown"}}}, "not_found"),
    ],
)
def test_no_substitution_on_provider_failure(status, body, error, monkeypatch):
    monkeypatch.setattr(literature.requests, "get", lambda *_a, **_k: Response(body, status))
    with pytest.raises(literature.CitationError, match=error):
        literature.lookup_citation("pubmed", "123")


def test_local_citation_endpoint_is_scoped(monkeypatch, tmp_path):
    (tmp_path / "design.js").write_text("export {}")
    calls = []

    def lookup(source, pmid):
        calls.append((source, pmid))
        if source == "semantic-scholar":
            raise literature.CitationError("rate_limited", 429)
        return {"pmid": pmid, "provider": source}

    monkeypatch.setattr(studio, "lookup_citation", lookup)
    with studio.Studio(tmp_path, tmp_path, 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            root = f"http://127.0.0.1:{server.server_port}/api/paper/"
            pubmed = root + "pubmed/123"
            headers = {"X-LigOpt-Paper": "1"}
            assert requests.get(pubmed, timeout=3).status_code == 403
            assert requests.get(pubmed + "?other", headers=headers, timeout=3).status_code == 403
            assert requests.get(root + "other/123", headers=headers, timeout=3).status_code == 404
            assert requests.get(pubmed, headers=headers, timeout=3).json()["pmid"] == "123"
            assert (
                requests.get(root + "semantic-scholar/123", headers=headers, timeout=3).status_code
                == 429
            )
            assert calls == [("pubmed", "123"), ("semantic-scholar", "123")]
        finally:
            server.shutdown()
            thread.join()
