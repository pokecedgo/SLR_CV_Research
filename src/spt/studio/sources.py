"""Papers: looked up live, checked live, never invented.

Every field of a source comes from arXiv, the DOI registry, the ACL Anthology
or Semantic Scholar. A paper enters the list only after its link is opened and
the title found there matches. Nothing here asks a language model for a paper.
"""

from __future__ import annotations

import gzip
import html
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import requests

from .store import CONFIG_DIR, STATE_DIR, now, read_json, write_json

# No name or email: the tool identifies itself, not the person using it.
UA = {"User-Agent": "keypoint-privacy-research-dashboard/1.0"}
ME, AUTO = "added by me", "auto-added"


class LookupFailed(RuntimeError):
    """A lookup or check failed. The message is shown to the user as is."""


@dataclass
class Source:
    title: str
    authors: list[str]
    year: int
    venue: str
    url: str
    key: str = ""
    doi: str = ""
    arxiv: str = ""
    acl: str = ""
    arxiv_category: str = ""
    peer_reviewed: bool = False
    abstract: str = ""
    summary: str = ""
    relevance: str = ""
    added_by: str = ME
    added: str = ""
    checked: str = ""               # when the link last matched the title
    found_for: str = ""             # the round whose finding led here
    why_not_added: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- identifiers
_ARXIV = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|arxiv:\s*|^)(\d{4}\.\d{4,5})(?:v\d+)?",
                    re.I)
_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", re.I)
_ACL = re.compile(r"aclanthology\.org/([A-Za-z0-9.\-]+?)(?:\.pdf|\.bib|/|$)|"
                  r"^(\d{4}\.[a-z0-9]+-[a-z0-9]+\.\d+)$", re.I)
_DOI = re.compile(r"(10\.\d{4,9}/[^\s\"<>]+)", re.I)


def parse_reference(text: str) -> tuple[str, str]:
    """("arxiv" | "acl" | "doi", id) from a link, DOI or id the user pasted."""
    text = text.strip()
    if m := _ARXIV_DOI.search(text):
        return "arxiv", m[1]
    if m := _ACL.search(text):
        return "acl", m[1] or m[2]
    if m := _DOI.search(text):
        return "doi", m[1].rstrip(".,;)")
    if m := _ARXIV.search(text):
        return "arxiv", m[1]
    raise LookupFailed("That does not look like a DOI, an arXiv link or an ACL Anthology "
                       "link. Example: arxiv.org/abs/2510.24887")


def normal_title(t: str) -> str:
    """Titles compared by letters and digits only: case, accents, braces and
    punctuation differ between sites, words must not."""
    t = unicodedata.normalize("NFKD", html.unescape(t))
    return re.sub(r"[^a-z0-9]+", " ", t.encode("ascii", "ignore").decode().lower()).strip()


def make_key(authors: list[str], year: int, title: str, taken: set[str]) -> str:
    last = re.sub(r"[^a-z]", "", normal_title(_surname(authors[0])).replace(" ", "")) \
        if authors else "anon"
    words = [w for w in normal_title(title).split()
             if len(w) > 3 and w not in {"with", "from", "that", "this", "based"}]
    base = f"{last}{year}{words[0] if words else ''}"
    key, n = base, 2
    while key in taken:
        key, n = f"{base}{n}", n + 1
    return key


def _surname(name: str) -> str:
    """"Daniele L. V. dos Santos" -> "dos Santos"."""
    if "," in name:
        return name.split(",")[0]
    parts = name.split()
    i = len(parts) - 1
    while i > 1 and parts[i - 1].islower():
        i -= 1
    return " ".join(parts[i:])


# -------------------------------------------------------------------- network
def _get(url: str, *, params=None, headers=None, tries: int = 4, timeout: int = 30,
         ask: dict | None = None):
    """GET (or POST `ask`) with patience for "too many requests". Other errors are
    not retried."""
    host = url.split("/")[2]
    for attempt in range(tries):
        try:
            r = requests.request("POST" if ask else "GET", url, params=params, json=ask,
                                 headers=UA | (headers or {}), timeout=timeout)
        except requests.RequestException as e:
            raise LookupFailed(f"Could not reach {host}. Check the internet "
                               "connection.") from e
        if r.status_code == 429 and attempt < tries - 1:
            time.sleep(2 * 2 ** attempt)
            continue
        if r.status_code == 404:
            raise LookupFailed(f"{host} has no such page.")
        if r.status_code == 429:
            raise LookupFailed(f"{host} is busy right now (too many requests).")
        if r.status_code >= 400:
            raise LookupFailed(f"{host} answered with an error ({r.status_code}).")
        return r
    raise AssertionError("unreachable")


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", html.unescape(text or "")).strip()


# ---------------------------------------------------------------------- arXiv
_NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


def parse_arxiv(xml: str) -> list[Source]:
    out = []
    for e in ET.fromstring(xml).findall("a:entry", _NS):
        link = e.findtext("a:id", "", _NS)
        m = re.search(r"abs/(\d{4}\.\d{4,5})", link)
        title = _clean(e.findtext("a:title", "", _NS))
        if not m or not title:
            continue                # older ids and error entries
        cat = e.find("x:primary_category", _NS)
        out.append(Source(
            title=title,
            authors=[_clean(a.findtext("a:name", "", _NS))
                     for a in e.findall("a:author", _NS)],
            year=int(e.findtext("a:published", "0000", _NS)[:4]),
            venue=_clean(e.findtext("x:journal_ref", "", _NS)) or "arXiv preprint",
            url=f"https://arxiv.org/abs/{m[1]}", arxiv=m[1],
            arxiv_category=cat.get("term", "") if cat is not None else "",
            abstract=_clean(e.findtext("a:summary", "", _NS))))
    return out


def fetch_arxiv(arxiv_id: str) -> Source:
    r = _get("https://export.arxiv.org/api/query", params={"id_list": arxiv_id})
    found = parse_arxiv(r.text)
    if not found:
        raise LookupFailed(f"arXiv has no paper {arxiv_id}.")
    return found[0]


def search_arxiv(query: str, n: int) -> list[Source]:
    words = " AND ".join(f"all:{w}" for w in query.split())
    r = _get("https://export.arxiv.org/api/query",
             params={"search_query": words, "max_results": n, "sortBy": "relevance"})
    return parse_arxiv(r.text)


# ------------------------------------------------------------------------ DOI
def fetch_doi(doi: str) -> Source:
    """Metadata from the DOI registry itself, via doi.org."""
    r = _get(f"https://doi.org/{doi}",
             headers={"Accept": "application/vnd.citationstyles.csl+json"})
    try:
        d = r.json()
    except ValueError as e:
        raise LookupFailed(f"The DOI registry returned no details for {doi}.") from e
    title = d.get("title")
    title = _clean(title[0] if isinstance(title, list) and title else title)
    date = next((d[k]["date-parts"][0][0] for k in
                 ("published", "issued", "published-online", "published-print")
                 if d.get(k, {}).get("date-parts", [[None]])[0][0]), None)
    if not title or not date:
        raise LookupFailed(f"The DOI registry has no title or year for {doi}.")
    venue = d.get("container-title") or (d.get("event") or {}).get("name") or ""
    venue = _clean(venue[0] if isinstance(venue, list) and venue else venue or "")
    kind = d.get("type", "")
    return Source(
        title=title,
        authors=[_clean(f"{a.get('given', '')} {a.get('family', a.get('literal', ''))}")
                 for a in d.get("author", [])],
        year=int(date), venue=venue or _clean(d.get("publisher")),
        url=f"https://doi.org/{doi}", doi=doi,
        peer_reviewed=bool(venue) and kind in {
            "journal-article", "article-journal", "proceedings-article",
            "paper-conference", "chapter", "book-chapter"},
        abstract=_clean(re.sub(r"<[^>]+>", " ", d.get("abstract", "") or "")))


# -------------------------------------------------------------- ACL Anthology
_FIELD = re.compile(r"^\s{4}(\w+) = (.*?),?$(?=\n\s{4}\w+ = |\n?\}?\s*\Z)", re.M | re.S)
_ACCENTS = {"'": "\u0301", "`": "\u0300", '"': "\u0308", "^": "\u0302", "~": "\u0303",
            "=": "\u0304", "c": "\u0327", "v": "\u030c", "u": "\u0306", "H": "\u030b",
            ".": "\u0307", "r": "\u030a", "k": "\u0328"}


def detex(s: str) -> str:
    """BibTeX text to plain Unicode, for the markup the Anthology uses."""
    s = re.sub(r"\{\\([a-zA-Z])\s*\{?\\?([a-zA-Z])\}?\}|\{\\(['`\"^~=.])\s*\{?\\?([a-zA-Z])\}?\}",
               lambda m: unicodedata.normalize(
                   "NFC", (m[2] or m[4]) + _ACCENTS.get(m[1] or m[3], "")), s)
    for tex, ch in {r"{\ss}": "ß", r"{\o}": "ø", r"{\O}": "Ø", r"{\ae}": "æ", r"{\l}": "ł",
                    r"{\textquotedblleft}": "“", r"{\textquotedblright}": "”",
                    r"{\textasciitilde}": "~", r"{\i}": "ı", r"{\&}": "&", r"\&": "&",
                    r"\%": "%", r"{\%}": "%", "---": "—", "--": "–"}.items():
        s = s.replace(tex, ch)
    return _clean(re.sub(r"[{}]", "", s))


def parse_acl_entry(entry: str) -> Source | None:
    f = {k: v.strip() for k, v in _FIELD.findall(entry)}
    strip = lambda v: v[1:-1] if v[:1] in "\"{" else v            # noqa: E731
    m = re.search(r"aclanthology\.org/([^/\"]+)", f.get("url", ""))
    if not m or "title" not in f or "author" not in f or "year" not in f:
        return None
    authors = []
    for a in re.split(r"\s+and\s+", detex(strip(f["author"]))):
        last, _, first = a.partition(", ")
        authors.append(f"{first} {last}".strip())
    return Source(
        title=detex(strip(f["title"])), authors=authors,
        year=int(re.sub(r"\D", "", f["year"])),
        venue=detex(strip(f.get("booktitle") or f.get("journal") or "ACL Anthology")),
        url=f"https://aclanthology.org/{m[1]}/", acl=m[1],
        doi=strip(f.get("doi", "")), peer_reviewed=True,
        abstract=detex(strip(f.get("abstract", ""))))


def fetch_acl(acl_id: str) -> Source:
    s = parse_acl_entry(_get(f"https://aclanthology.org/{acl_id}.bib").text)
    if s is None:
        raise LookupFailed(f"The ACL Anthology entry {acl_id} could not be read.")
    return s


def acl_signlang(state_dir: Path = STATE_DIR, max_age_days: int = 30) -> list[Source]:
    """Every Anthology paper about sign language, from its official bulk export.

    The Anthology has no search API, so its published export (about 47 MB) is
    downloaded, cut down to sign-language papers, and that small list is kept.
    """
    cache = Path(state_dir) / "cache" / "acl_sign_language.json"
    if cache.exists() and time.time() - cache.stat().st_mtime < max_age_days * 86400:
        return [Source(**d) for d in read_json(cache, [])]
    raw = _get("https://aclanthology.org/anthology+abstracts.bib.gz", timeout=180).content
    entries = re.split(r"\n(?=@)", gzip.decompress(raw).decode("utf-8"))
    papers = [s for e in entries if re.search(r"sign(?:ed)?[ -]+language", e, re.I)
              and not e.startswith("@proceedings") and (s := parse_acl_entry(e))]
    write_json(cache, [asdict(p) for p in papers])
    return papers


def search_acl(query: str, n: int, state_dir: Path = STATE_DIR,
               max_age_days: int = 30) -> list[Source]:
    words = set(normal_title(query).split()) - {"sign", "language"}
    scored = []
    for p in acl_signlang(state_dir, max_age_days):
        title, body = normal_title(p.title), normal_title(p.abstract)
        score = sum(3 * (w[:6] in title) + (w[:6] in body) for w in words)
        if score:
            scored.append((score, p.year, p))
    return [p for *_, p in sorted(scored, key=lambda x: (-x[0], -x[1]))[:n]]


# ----------------------------------------------------------- Semantic Scholar
def search_semantic_scholar(query: str, n: int, api_key: str = "") -> list[Source]:
    r = _get("https://api.semanticscholar.org/graph/v1/paper/search",
             params={"query": query, "limit": n, "fields":
                     "title,year,venue,authors,abstract,externalIds,publicationTypes"},
             headers={"x-api-key": api_key} if api_key else None)
    out = []
    for p in r.json().get("data") or []:
        ids = p.get("externalIds") or {}
        arxiv, acl, doi = ids.get("ArXiv", ""), ids.get("ACL", ""), ids.get("DOI", "")
        if not (p.get("title") and p.get("year")):
            continue
        url = (f"https://aclanthology.org/{acl}/" if acl else
               f"https://doi.org/{doi}" if doi and not _ARXIV_DOI.search(doi) else
               f"https://arxiv.org/abs/{arxiv}" if arxiv else "")
        out.append(Source(
            title=_clean(p["title"]), authors=[a["name"] for a in p.get("authors") or []],
            year=int(p["year"]), venue=_clean(p.get("venue")), url=url,
            doi="" if _ARXIV_DOI.search(doi) else doi, arxiv=arxiv, acl=acl,
            abstract=_clean(p.get("abstract"))))
    return out


def record_semantic_scholar(papers: list[Source], api_key: str = "") -> list[dict | None]:
    """What Semantic Scholar has on these exact papers, by ID, in one request."""
    ids = [f"ACL:{s.acl}" if s.acl else f"DOI:{s.doi}" if s.doi else f"ARXIV:{s.arxiv}"
           for s in papers]
    return _get("https://api.semanticscholar.org/graph/v1/paper/batch",
                params={"fields": "title,venue,abstract,externalIds,publicationTypes"},
                headers={"x-api-key": api_key} if api_key else None, ask={"ids": ids}).json()


# ---------------------------------------------------------------- live checks
def verify(candidate: Source) -> Source:
    """Open the paper's own record and return it, if the title is the same.

    Returns the registry's version, so authors, year and venue come from the
    publisher's record and not from whichever search engine found the paper.
    """
    if candidate.acl:
        live = fetch_acl(candidate.acl)
    elif candidate.doi:
        live = fetch_doi(candidate.doi)
    elif candidate.arxiv:
        live = fetch_arxiv(candidate.arxiv)
    else:
        raise LookupFailed("It has no DOI, arXiv ID or ACL Anthology ID.")
    if normal_title(live.title) != normal_title(candidate.title):
        raise LookupFailed(f"Its link leads to a paper with a different title: "
                           f"“{live.title}”.")
    page = _get(live.url) if live.acl or live.arxiv else None
    if page is not None:
        m = re.search(r'<meta[^>]+name="?citation_title"?[^>]+content="([^"]+)"', page.text) \
            or re.search(r'<meta[^>]+content="([^"]+)"[^>]+name="?citation_title"?', page.text)
        if not m or normal_title(m[1]) != normal_title(live.title):
            raise LookupFailed("The page its link opens does not show that title.")
        if live.acl and (m := re.search(r'acl-abstract.*?<p>(.*?)</div>',
                                        page.text, re.S)):
            live.abstract = _clean(re.sub(r"<[^>]+>", "", m[1]))
    live.arxiv = live.arxiv or candidate.arxiv
    live.doi = live.doi or candidate.doi
    live.abstract = live.abstract or candidate.abstract
    live.checked = now()
    return live


def with_record(s: Source, record: dict | None) -> Source:
    """Fill a missing abstract, and swap a preprint for its published version.

    Only from a record with the same title. A DOI is followed to the registry;
    without one, the record must name a conference or journal venue.
    """
    if not record or normal_title(record.get("title") or "") != normal_title(s.title):
        return s
    s = replace(s, abstract=s.abstract or _clean(record.get("abstract")))
    if s.peer_reviewed:
        return s
    doi = (record.get("externalIds") or {}).get("DOI", "")
    if doi and not _ARXIV_DOI.search(doi):
        try:
            live = verify(replace(s, doi=doi))
        except LookupFailed:
            return s
        return replace(live, relevance=s.relevance, found_for=s.found_for,
                       arxiv_category=s.arxiv_category, why_not_added=s.why_not_added)
    venue = _clean(record.get("venue"))
    if venue and "arxiv" not in venue.lower() and \
            "Conference" in (record.get("publicationTypes") or []):
        return replace(s, venue=venue, peer_reviewed=True)
    return s


def check_suggestions(library: Library, api_key: str = "") -> list[str]:
    """Open every unchecked suggestion's link and complete its record.

    Returns what went wrong, in words for the user. A paper whose link fails
    stays in the list, unchecked, with the reason.
    """
    problems, done = [], []
    for old in [s for s in library.suggested if not s.checked]:
        try:
            live = verify(old)
        except LookupFailed as e:
            old.why_not_added = [str(e)]
            problems.append(f"“{old.title}”: {e}")
            continue
        done.append((old, replace(live, relevance=old.relevance, found_for=old.found_for,
                                  why_not_added=old.why_not_added)))
    try:
        records = record_semantic_scholar([new for _, new in done], api_key) if done else []
    except LookupFailed as e:
        # Left unchecked, so the next check asks again for what is missing.
        problems.append(f"Semantic Scholar: {e}")
        records = []
    for (old, new), record in zip(done, records):
        library.suggested[library.suggested.index(old)] = with_record(new, record)
    library.save()
    return problems


def lookup(text: str) -> Source:
    """A paper the user asked for by DOI, arXiv or Anthology link."""
    kind, ident = parse_reference(text)
    found = {"arxiv": fetch_arxiv, "acl": fetch_acl, "doi": fetch_doi}[kind](ident)
    return verify(found)


# ------------------------------------------------------------------ relevance
_SIGN = re.compile(r"\bsign(?:ed)?[ -]languages?\b|\bsigners?\b|\bsign recognition\b", re.I)
_POINTS = r"key-?points?|landmarks?|skelet(?:al|on)|\bposes?\b|pose[ -]"
_READING = r"recogni|understanding|classif|identif"
#: topic -> (what it is, what the title or abstract must contain, all of it)
TOPICS = {
    "privacy": ("hiding or revealing who is signing", (
        r"anonymi[sz]|privacy|de-?identif|biometric|signer[ -](?:identif|appearance)|"
        r"signer.s identity|identity of (?:the )?signer|obfuscat\w* identity",)),
    "keypoints": ("recognising signs from body keypoints", (_POINTS, _READING)),
    "face": ("what the face adds to reading signs", (
        r"non-?manual|facial|\bface\b|mouthing|eyebrow", _READING)),
    "new_people": ("reading signs from new people", (
        r"signer[ -]independen|unseen signer|cross-signer", _READING)),
}


def on_topic(topic: str, text: str) -> bool:
    return all(re.search(p, text, re.I) for p in TOPICS[topic][1])


def relevance(s: Source, topics: list[str]) -> tuple[bool, str]:
    """(clearly relevant, why), by plain rules on the title and abstract.

    Clearly relevant = about sign language, and its title is about a topic of
    this round's finding. A topic met only in the abstract is not enough to add
    a paper without asking, except signer privacy, which few papers mention.
    """
    text = f"{s.title}. {s.abstract}"
    if not _SIGN.search(text):
        return False, "It does not mention sign language."
    for t in topics:
        if on_topic(t, s.title):
            return True, f"Its title is about sign language and {TOPICS[t][0]}."
    if "privacy" in topics and on_topic("privacy", s.abstract):
        return True, f"Its abstract covers sign language and {TOPICS['privacy'][0]}."
    for t in topics:
        if on_topic(t, text):
            return False, (f"Its abstract mentions {TOPICS[t][0]}, but the title is about "
                           "something else.")
    return False, "It is about sign language, but not about this finding's topic."


def search_plan(r, colour: str) -> tuple[list[str], list[str]]:
    """(topics, queries) for a round's finding. Generic words only: no data."""
    if r.regions.get("face", 0):
        return (["privacy", "face", "keypoints"],
                ["sign language facial non-manual pose", "sign language anonymization face"])
    if colour == "red":
        return (["privacy", "keypoints"],
                ["sign language signer identification pose", "sign language anonymization"])
    return (["privacy", "keypoints", "new_people"],
            ["sign language recognition keypoint selection", "sign language privacy pose"])


# ------------------------------------------------------------------ the store
class Library:
    """The Sources tab: papers in the paper's bibliography, and suggestions."""

    def __init__(self, state_dir: Path = STATE_DIR):
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / "sources.json"
        seed = CONFIG_DIR / "seed_sources.json"
        d = read_json(self.path, None)
        if d is None:
            d = {"sources": read_json(seed, []), "suggested": [], "dismissed": []}
        self.sources = [Source(**x) for x in d["sources"]]
        self.suggested = [Source(**x) for x in d["suggested"]]
        self.dismissed: list[str] = d["dismissed"]

    def save(self) -> None:
        write_json(self.path, {"sources": [asdict(s) for s in self.sources],
                               "suggested": [asdict(s) for s in self.suggested],
                               "dismissed": self.dismissed})

    def get(self, key: str) -> Source | None:
        return next((s for s in self.sources if s.key == key), None)

    def has(self, s: Source) -> bool:
        return any(same_paper(s, x) for x in self.sources)

    def add(self, s: Source, added_by: str) -> Source:
        """Add a checked paper. Refuses one whose link was never verified."""
        if not s.checked:
            raise LookupFailed("Its link has not been checked, so it was not added.")
        if self.has(s):
            raise LookupFailed("That paper is already in your sources.")
        s.key = make_key(s.authors, s.year, s.title, {x.key for x in self.sources})
        s.added_by, s.added, s.why_not_added = added_by, now(), []
        s.summary = s.summary or first_sentences(s.abstract)
        self.sources.append(s)
        self.suggested = [x for x in self.suggested if not same_paper(x, s)]
        self.save()
        return s

    def suggest(self, s: Source, reasons: list[str]) -> bool:
        if (self.has(s) or any(same_paper(s, x) for x in self.suggested)
                or normal_title(s.title) in self.dismissed):
            return False
        s.why_not_added = reasons
        self.suggested.append(s)
        self.save()
        return True

    def dismiss(self, s: Source) -> None:
        self.dismissed.append(normal_title(s.title))
        self.suggested = [x for x in self.suggested if not same_paper(x, s)]
        self.save()

    def remove(self, key: str) -> None:
        self.sources = [s for s in self.sources if s.key != key]
        self.save()


def same_paper(a: Source, b: Source) -> bool:
    ids = [(a.doi.lower(), b.doi.lower()), (a.arxiv, b.arxiv), (a.acl, b.acl)]
    return any(x and x == y for x, y in ids) or \
        normal_title(a.title) == normal_title(b.title)


def first_sentences(text: str, n: int = 2) -> str:
    """The abstract's own opening, used when no AI summary is available."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())
    return " ".join(parts[:n])


# --------------------------------------------------------------- after a lock
def judge(s: Source, topics: list[str]) -> tuple[bool, list[str], str]:
    """(may be auto-added, reasons if not, relevance) before the live check."""
    problems = []
    if not (s.doi or s.arxiv or s.acl):
        problems.append("It has no DOI, arXiv ID or ACL Anthology ID.")
    ok, why = relevance(s, topics)
    if not ok:
        problems.append(why)
    return not problems, problems, why


def find_papers(r, colour: str, settings: dict, library: Library,
                api_key: str = "") -> dict:
    """Search the three allowed places for papers on a round's finding.

    Returns {"added": [...], "suggested": [...], "problems": [...]}. A paper is
    auto-added only if every rule holds; anything else real and on topic waits
    for the user.
    """
    conf = settings["search"]
    topics, queries = search_plan(r, colour)
    n = conf["results_per_source"]
    engines = {
        "Semantic Scholar": lambda q: search_semantic_scholar(q, n, api_key),
        "arXiv": lambda q: search_arxiv(q, n),
        "ACL Anthology": lambda q: search_acl(q, n, library.state_dir,
                                              conf["acl_refresh_days"]),
    }

    def ask(name: str) -> tuple[list[Source], str]:
        hits: list[Source] = []
        for i, q in enumerate(queries):
            if i and name == "arXiv":
                time.sleep(3)           # arXiv asks for 3 s between requests
            try:
                hits += engines[name](q)
            except LookupFailed as e:
                return hits, f"{name}: {e}"
        return hits, ""

    found: list[Source] = []
    problems = []
    with ThreadPoolExecutor(len(engines)) as pool:      # one thread per website
        for hits, problem in pool.map(ask, engines):
            problems += [problem] if problem else []
            found += [p for i, p in enumerate(hits) if not any(
                same_paper(p, x) for x in found + hits[:i])]

    ranked = []
    for p in found:
        if library.has(p) or normal_title(p.title) in library.dismissed:
            continue
        good, reasons, why = judge(p, topics)
        if not _SIGN.search(f"{p.title} {p.abstract}"):
            continue                    # off topic: not worth a suggestion
        # Earlier topics matter more to the finding; a title counts double.
        hits = sum((len(topics) - i) * (2 * on_topic(t, p.title) + on_topic(t, p.abstract))
                   for i, t in enumerate(topics))
        ranked.append((good, hits, p.year, p, reasons, why))
    ranked.sort(key=lambda x: (-x[0], -x[1], -x[2]))

    added, suggested = [], []
    for good, _hits, _year, p, reasons, why in ranked:
        if len(added) >= conf["max_auto_add_per_round"] and \
                len(suggested) >= conf["max_suggestions_per_round"]:
            break
        p.found_for = r.id
        if good and len(added) < conf["max_auto_add_per_round"]:
            try:
                live = verify(p)
            except LookupFailed as e:
                reasons = [str(e)]
            else:
                live.relevance, live.found_for = why, r.id
                if live.peer_reviewed or live.arxiv_category in conf["arxiv_categories"]:
                    added.append(library.add(live, AUTO))
                    continue
                p, reasons = live, ["It is not from a peer-reviewed venue or a "
                                    "recognised arXiv field."]
        elif good:
            reasons = ["It passed the topic check, but this round already added "
                       f"{conf['max_auto_add_per_round']} papers."]
        if len(suggested) < conf["max_suggestions_per_round"]:
            p.relevance = why
            if library.suggest(p, reasons):
                suggested.append(p)
    if suggested:
        check_suggestions(library, api_key)     # a failed check shows on its card
    return {"added": added, "suggested": suggested, "problems": problems}
