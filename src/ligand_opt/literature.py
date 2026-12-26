"""Read public identity and bibliographic metadata using validated public identifiers."""

from __future__ import annotations

import os
import re
from urllib.parse import quote

import requests

PROVIDERS = ("pubmed", "semantic-scholar")
PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
SCHOLAR = "https://api.semanticscholar.org/graph/v1/paper/PMID:"
DOI = re.compile(r"10\.[0-9]{4,9}/[-._;()/:a-z0-9]{1,180}", re.I | re.ASCII)
UNIPROT = re.compile(r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})")


class CitationError(ValueError):
    def __init__(self, code, status):
        super().__init__(code)
        self.status = status


def _get_record(url, **kwargs):
    try:
        response = requests.get(url, timeout=(4, 10), allow_redirects=False, **kwargs)
        if response.status_code in {404, 429}:
            raise CitationError(
                "rate_limited" if response.status_code == 429 else "not_found", response.status_code
            )
        if response.status_code != 200:
            raise CitationError("provider_error", 502)
        body = response.json()
        if not isinstance(body, dict):
            raise CitationError("invalid_record", 502)
        return body
    except CitationError:
        raise
    except (requests.RequestException, ValueError) as exc:
        raise CitationError("provider_error", 502) from exc


def _pdb(identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r"[0-9][A-Z0-9]{3}", identifier):
        raise CitationError("invalid_record", 400)
    url = "https://data.rcsb.org/rest/v1/core/entry/" + identifier
    entry = _get_record(url)
    if entry.get("rcsb_id") != identifier:
        raise CitationError("invalid_record", 502)
    return entry, url


def public_identity(identifier: str) -> dict:
    """Return only accession, display labels and provenance, never sequences or coordinates."""
    if not isinstance(identifier, str):
        raise CitationError("invalid_record", 400)
    if UNIPROT.fullmatch(identifier):
        url = "https://rest.uniprot.org/uniprotkb/" + identifier + ".json"
        value = _get_record(url, params={"fields": "accession,id,organism_name,organism_id"})
        species = value.get("organism")
        name = species.get("scientificName") if isinstance(species, dict) else None
        if (
            value.get("primaryAccession") != identifier
            or not isinstance(name, str)
            or not name.strip()
            or not isinstance(value.get("uniProtkbId"), str)
        ):
            raise CitationError("invalid_record", 502)
        record = {
            "accession": identifier,
            "entry": value["uniProtkbId"][:100],
            "organism": name[:250],
        }
        if isinstance(species.get("taxonId"), int):
            record["taxon_id"] = species["taxonId"]
        source = "uniprot"
    else:
        entry, url = _pdb(identifier)
        info = entry.get("struct")
        title = info.get("title") if isinstance(info, dict) else None
        if not isinstance(title, str) or not title.strip():
            raise CitationError("invalid_record", 502)
        record = {"entry_id": identifier, "title": title.strip()[:500]}
        source = "rcsb"
    return {"identifier": identifier, "record": record, "source": source, "url": url}


def doi_citation(provider: str, doi: str, expected_pmid: str = "") -> dict:
    """Validate the returned DOI before projecting an index record onto citation fields."""
    if (
        not isinstance(doi, str)
        or not DOI.fullmatch(doi)
        or any(part in {"", ".", ".."} for part in doi.split("/"))
    ):
        raise CitationError("invalid_doi", 400)
    if not isinstance(expected_pmid, str) or not re.fullmatch(
        r"(?:[1-9][0-9]{0,8})?", expected_pmid
    ):
        raise CitationError("invalid_pmid", 400)
    doi = doi.lower()
    if provider == "crossref":
        url = "https://api.crossref.org/works/" + quote(doi, safe="/")
        item = _get_record(url).get("message")
        if not isinstance(item, dict) or str(item.get("DOI", "")).lower() != doi:
            raise CitationError("invalid_record", 502)
        titles = item.get("title")
        title = titles[0] if isinstance(titles, list) and titles else None
        journal = item.get("container-title")
        fields = (
            {"journal": journal[0][:200]}
            if isinstance(journal, list) and journal and isinstance(journal[0], str)
            else {}
        )
    elif provider == "europe_pmc":
        result = _get_record(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                "query": f'DOI:"{doi}" AND SRC:MED',
                "format": "json",
                "resultType": "lite",
                "pageSize": 2,
            },
        )
        results = result.get("resultList")
        rows = results.get("result") if isinstance(results, dict) else None
        if not isinstance(rows, list):
            raise CitationError("invalid_record", 502)
        if not rows:
            raise CitationError("not_found", 404)
        if len(rows) != 1 or result.get("hitCount", 1) != 1:
            raise CitationError("ambiguous_pmid", 409)
        item = rows[0]
        if (
            not isinstance(item, dict)
            or item.get("source") != "MED"
            or str(item.get("doi", "")).lower() != doi
            or not re.fullmatch(r"[1-9][0-9]{0,8}", str(item.get("id", "")))
        ):
            raise CitationError("invalid_record", 502)
        title = item.get("title")
        pmid = str(item["id"])
        url = "https://europepmc.org/article/MED/" + pmid
        fields = {
            "pmid": pmid,
            "expected_pmid": expected_pmid,
            "match": pmid == expected_pmid if expected_pmid else None,
        }
    else:
        raise CitationError("invalid_record", 400)
    if not isinstance(title, str) or not title.strip():
        raise CitationError("invalid_record", 502)
    return {"provider": provider, "doi": doi, "title": title.strip()[:500], "url": url, **fields}


def pdb_publication(identifier: str, expected_pmid: str = "") -> dict:
    """Project a PDB entry onto citation fields only. No user text, paths or file data."""
    if not isinstance(expected_pmid, str) or not re.fullmatch(
        r"(?:[1-9][0-9]{0,8})?", expected_pmid
    ):
        raise CitationError("invalid_pmid", 400)
    entry, url = _pdb(identifier)
    paper = entry.get("rcsb_primary_citation")
    title = paper.get("title") if isinstance(paper, dict) else None
    if not isinstance(title, str) or not title.strip():
        raise CitationError("citation_absent", 404)
    observed = str(paper.get("pdbx_database_id_PubMed", ""))
    if not re.fullmatch(r"[1-9][0-9]{0,8}", observed):
        observed = ""
    return {
        "identifier": identifier,
        "title": title.strip()[:500],
        "source": "rcsb",
        "url": url,
        "pmid": observed,
        "expected_pmid": expected_pmid,
        "match": observed == expected_pmid if observed and expected_pmid else None,
    }


def lookup_citation(provider: str, pmid: str) -> dict:
    if (
        provider not in PROVIDERS
        or not isinstance(pmid, str)
        or not re.fullmatch(r"[1-9][0-9]{0,8}", pmid)
    ):
        raise CitationError("invalid_pmid", 400)

    if provider == "pubmed":
        url = PUBMED
        params = {"db": "pubmed", "id": pmid, "retmode": "json"}
        headers = {}
    else:
        url = SCHOLAR + pmid
        params = {"fields": "title,year,externalIds,venue"}
        token = os.environ.get("S2_API_KEY")
        headers = {"x-api-key": token} if token else {}
    body = _get_record(url, headers=headers, params=params)

    try:
        if provider == "pubmed":
            record = body["result"].get(pmid, {})
            if record.get("error") or not record:
                raise CitationError("not_found", 404)
            observed = record["uid"]
            title = record["title"]
            venue = record.get("fulljournalname") or record.get("source")
            date = record.get("pubdate")
            href = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        else:
            observed = body["externalIds"]["PubMed"]
            title, venue, date = body["title"], body.get("venue"), body.get("year")
            paper = body["paperId"]
            if not re.fullmatch(r"[a-f0-9]{40}", paper):
                raise CitationError("invalid_record", 502)
            href = f"https://www.semanticscholar.org/paper/{paper}"
    except (KeyError, TypeError, AttributeError) as exc:
        raise CitationError("invalid_record", 502) from exc
    if str(observed) != pmid or not isinstance(title, str) or not title.strip():
        raise CitationError("invalid_record", 502)
    return {
        "provider": provider,
        "pmid": pmid,
        "title": title.strip()[:2000],
        "journal": str(venue or "")[:200],
        "date": str(date or "")[:60],
        "url": href,
    }
