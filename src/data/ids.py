# ids.py - convert the "doi" column into an id accepted by the Semantic Scholar API
DOI_PREFIXES = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:")


def to_s2_id(link):
    """Semantic Scholar URL -> paper id; DOI -> 'DOI:<doi>'; other links (ceur-ws.org) -> None."""
    if not isinstance(link, str) or not link.strip():
        return None
    s = link.strip()
    if "semanticscholar.org/paper/" in s:
        return s.rstrip("/").split("/")[-1]
    for prefix in DOI_PREFIXES:
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
            break
    return "DOI:" + s if s.startswith("10.") else None
