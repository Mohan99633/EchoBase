"""EchoBase Free/Open-Source SearXNG Web Retrieval & Grounded Web Fallback Engine."""

import asyncio
import ipaddress
import logging
import re
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple
import httpx
from app.core.config import get_settings
from app.core.schemas import DocumentMetadata, SearchResult, WebSearchResult
from app.retrieval.reranker import LocalCrossEncoderReranker, MockReranker

logger = logging.getLogger(__name__)


def classify_source_trust(domain: str) -> Tuple[str, float]:
    """Classify domain trust into Levels A-E and return (level_name, trust_multiplier)."""
    d = domain.lower().strip()
    # Level A: Authoritative (government, official institutions, official docs)
    if (
        any(d.endswith(s) for s in [".gov", ".gov.in", ".nic.in", ".mil", ".edu", ".ac.in"])
        or any(d == s or d.endswith("." + s) for s in ["nasa.gov", "who.int", "isro.gov.in", "docs.python.org", "developer.mozilla.org", "pypi.org"])
    ):
        return "LEVEL_A_AUTHORITATIVE", 1.0

    # Level B: Trusted References (Wikipedia, Wikimedia, Britannica)
    if any(d == s or d.endswith("." + s) for s in ["wikipedia.org", "wikimedia.org", "britannica.com", "w3.org", "ietf.org"]):
        return "LEVEL_B_TRUSTED_REFERENCE", 0.90

    # Level C: Reputable Publications & Established Tech Resources
    if any(
        d == s or d.endswith("." + s)
        for s in [
            "github.com", "stackoverflow.com", "geeksforgeeks.org", "reuters.com",
            "bbc.com", "thehindu.com", "nature.com", "arxiv.org", "sciencedirect.com",
            "pib.gov.in", "ndtv.com", "indianexpress.com"
        ]
    ):
        return "LEVEL_C_REPUTABLE", 0.80

    # Level E: Low Quality / User Generated / Content Farms
    if any(d == s or d.endswith("." + s) for s in ["medium.com", "quora.com", "blogspot.com", "wordpress.com", "answers.com"]):
        return "LEVEL_E_LOW_QUALITY", 0.40

    # Level D: General Web
    return "LEVEL_D_GENERAL_WEB", 0.65


class SearXNGWebRetriever:
    """Production-grade Web Search Fallback using open-source SearXNG with SSRF protection, HTML text extraction, and cross-encoder reranking."""

    # Blocked IP ranges for SSRF mitigation
    PRIVATE_NETWORKS = [
        ipaddress.ip_network("127.0.0.0/8"),
        ipaddress.ip_network("10.0.0.0/8"),
        ipaddress.ip_network("172.16.0.0/12"),
        ipaddress.ip_network("192.168.0.0/16"),
        ipaddress.ip_network("169.254.0.0/16"),
        ipaddress.ip_network("::1/128"),
        ipaddress.ip_network("fc00::/7"),
        ipaddress.ip_network("fe80::/10"),
    ]

    def __init__(
        self,
        searxng_url: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_results: Optional[int] = None,
        max_pages: Optional[int] = None,
        enabled: Optional[bool] = None,
    ):
        self.settings = get_settings()
        self.searxng_url = searxng_url or getattr(self.settings, "SEARXNG_URL", "http://localhost:8080")
        self.timeout = timeout_seconds or getattr(self.settings, "SEARXNG_TIMEOUT_SECONDS", 5.0)
        self.max_results = max_results or getattr(self.settings, "SEARXNG_MAX_RESULTS", 10)
        self.max_pages = max_pages or getattr(self.settings, "SEARXNG_MAX_PAGES", 3)
        self.enabled = (
            enabled if enabled is not None else getattr(self.settings, "SEARCH_WEB_ENABLED", True)
        )
        self.user_agent = getattr(
            self.settings,
            "SEARXNG_USER_AGENT",
            "EchoBase-VoiceRAG/1.0 (Indic-Multilingual-Search)",
        )
        self._reranker = None

    def _get_reranker(self):
        if self._reranker is None:
            if self.settings.is_cloud_mode:
                self._reranker = MockReranker()
            else:
                self._reranker = LocalCrossEncoderReranker()
        return self._reranker

    def is_safe_url(self, url: str) -> bool:
        """Validate URL to prevent SSRF and unsafe protocols."""
        try:
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme not in ("http", "https"):
                return False

            hostname = parsed.hostname
            if not hostname:
                return False

            # Disallow localhost / metadata domains
            if hostname.lower() in ("localhost", "127.0.0.1", "metadata.google.internal", "instance-data"):
                return False

            # Check if hostname resolves to private IP
            try:
                ip = ipaddress.ip_address(hostname)
                for net in self.PRIVATE_NETWORKS:
                    if ip in net:
                        return False
            except ValueError:
                # Not a raw IP, domain name is acceptable
                pass

            return True
        except Exception:
            return False

    @staticmethod
    def clean_html_content(html: str) -> str:
        """Extract meaningful text passages from HTML page content, removing boilerplate/scripts/tags."""
        if not html:
            return ""

        # Remove scripts, styles, noscripts, svgs, and forms
        cleaned = re.sub(r"<(script|style|noscript|svg|form|nav|footer|header|aside)[^>]*>.*?</\1>", " ", html, flags=re.DOTALL | re.IGNORECASE)
        # Remove all remaining HTML tags
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        # Unescape entities
        cleaned = re.sub(r"&[a-zA-Z0-9#]+;", " ", cleaned)
        # Normalize whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def chunk_extracted_text(text: str, chunk_size: int = 400, chunk_overlap: int = 50) -> List[str]:
        """Split clean web page text into distinct, contextual passages."""
        if not text or len(text) < 40:
            return []

        sentences = re.split(r"(?<=[.!?।\n])\s+", text)
        chunks = []
        current_chunk = []
        current_len = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            current_chunk.append(sentence)
            current_len += len(sentence)
            if current_len >= chunk_size:
                passage = " ".join(current_chunk)
                if len(passage) > 50:
                    chunks.append(passage)
                # Keep last sentence for overlap
                current_chunk = [sentence] if chunk_overlap > 0 else []
                current_len = len(sentence) if chunk_overlap > 0 else 0

        if current_chunk:
            passage = " ".join(current_chunk)
            if len(passage) > 50:
                chunks.append(passage)

        return chunks

    async def search_duckduckgo_fallback(
        self, query: str, language: str = "en"
    ) -> List[Dict[str, Any]]:
        """Query DuckDuckGo HTML endpoint as a zero-config open-web fallback when local SearXNG is offline."""
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
        headers = {"User-Agent": self.user_agent}

        try:
            async with httpx.AsyncClient(timeout=3.5, follow_redirects=True) as client:
                resp = await client.get(url, headers=headers)
                if resp.status_code != 200:
                    return []

                # Extract result links and snippets
                pattern = r'<a class="result__url"[^>]*href="([^"]+)"[^>]*>.*?</a>.*?<a class="result__snippet"[^>]*>(.*?)</a>'
                items = re.findall(pattern, resp.text, re.DOTALL)
                results: List[Dict[str, Any]] = []

                for raw_url, raw_snip in items[: self.max_results]:
                    # Decode destination URL from DDG redirect wrapper
                    dest_url = raw_url
                    if "uddg=" in raw_url:
                        match = re.search(r"uddg=([^&]+)", raw_url)
                        if match:
                            dest_url = urllib.parse.unquote(match.group(1))

                    clean_snip = re.sub(r"<[^>]+>", "", raw_snip).strip()
                    clean_snip = re.sub(r"&[a-zA-Z0-9#]+;", " ", clean_snip).strip()

                    parsed_domain = urllib.parse.urlparse(dest_url).netloc
                    title = f"Web Result ({parsed_domain})"

                    if clean_snip:
                        results.append(
                            {
                                "url": dest_url,
                                "title": title,
                                "content": clean_snip,
                                "snippet": clean_snip,
                                "source_engine": "duckduckgo",
                            }
                        )

                return results
        except Exception as e:
            logger.info(f"DuckDuckGo web search fallback failed: {e}")
            return []

    async def search_live_weather_fallback(self, query: str) -> List[Dict[str, Any]]:
        """Query free Open-Meteo API when query asks about weather in a city."""
        q_lower = query.lower()
        if not any(w in q_lower for w in ["weather", "temperature", "forecast", "climate", "వాతావరణం", "मौसम", "வானிலை"]):
            return []

        cities = ["chennai", "delhi", "mumbai", "kolkata", "bengaluru", "bangalore", "hyderabad", "pune", "ahmedabad", "jaipur", "lucknow", "chandigarh"]
        target_city = None
        for c in cities:
            if c in q_lower:
                target_city = c
                break

        if not target_city:
            words = [w for w in re.findall(r"[a-zA-Z]+", q_lower) if len(w) > 3 and w not in ["what", "weather", "today", "tomorrow", "forecast", "temperature", "current", "tell"]]
            if words:
                target_city = words[-1]

        if not target_city:
            return []

        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={target_city}&count=1"
                r_geo = await client.get(geo_url)
                geo_data = r_geo.json()
                results = geo_data.get("results", [])
                if not results:
                    return []
                lat = results[0]["latitude"]
                lon = results[0]["longitude"]
                name = results[0]["name"]
                country = results[0].get("country", "")

                weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
                r_w = await client.get(weather_url)
                curr = r_w.json().get("current_weather", {})
                temp = curr.get("temperature")
                wind = curr.get("windspeed")
                time_str = curr.get("time", "")

                snippet = f"Live real-time weather update for {name}, {country}: The current temperature is {temp}°C with wind speed of {wind} km/h. Conditions recorded at {time_str}."
                return [
                    {
                        "url": f"https://open-meteo.com/en/docs?latitude={lat}&longitude={lon}",
                        "title": f"Live Weather - {name} ({country})",
                        "content": snippet,
                        "snippet": snippet,
                        "source_engine": "open_meteo",
                    }
                ]
        except Exception as e:
            logger.info(f"Open-Meteo live weather fallback failed: {e}")
            return []

    async def search_wikipedia_fallback(
        self, query: str, language: str = "en"
    ) -> List[Dict[str, Any]]:
        """Query Wikipedia API as a trusted Tier-1 encyclopedic reference for general knowledge queries."""
        wiki_lang = language if language in ["en", "hi", "te", "ta", "bn", "mr", "gu", "kn", "ml", "pa", "or", "as", "ne", "ur", "sa"] else "en"
        clean_q = re.sub(r"[^\w\s\u0900-\u0DFF\u0600-\u06FF]", "", query).strip()
        if not clean_q:
            return []

        url = f"https://{wiki_lang}.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": clean_q,
            "format": "json",
            "srlimit": "3",
            "utf8": "1",
        }
        headers = {"User-Agent": self.user_agent}

        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                resp = await client.get(url, params=params, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    items = data.get("query", {}).get("search", [])
                    results = []
                    for item in items:
                        title = item.get("title", "")
                        raw_snip = item.get("snippet", "")
                        clean_snip = self.clean_html_content(raw_snip)
                        page_url = f"https://{wiki_lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                        if clean_snip and len(clean_snip) > 20:
                            results.append(
                                {
                                    "url": page_url,
                                    "title": f"{title} — Wikipedia",
                                    "content": clean_snip,
                                    "snippet": clean_snip,
                                    "source_engine": "wikipedia",
                                }
                            )
                    return results
        except Exception as e:
            logger.info(f"Wikipedia fallback failed: {e}")
            return []

    async def search_raw(
        self, query: str, language: str = "en"
    ) -> List[Dict[str, Any]]:
        """Query SearXNG JSON API endpoint asynchronously, falling back to DuckDuckGo, Open-Meteo, and Wikipedia."""
        if not self.enabled:
            return []

        search_endpoint = f"{self.searxng_url.rstrip('/')}/search"
        params = {
            "q": query,
            "format": "json",
            "language": language if language != "all" else "all",
            "safesearch": "1",
        }
        headers = {"User-Agent": self.user_agent}

        try:
            # Fast 0.5s connect timeout for local SearXNG check
            searx_timeout = httpx.Timeout(timeout=self.timeout, connect=0.5)
            async with httpx.AsyncClient(timeout=searx_timeout) as client:
                resp = await client.get(search_endpoint, params=params, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    results = data.get("results", [])
                    if results:
                        return results
        except Exception:
            pass

        # 1. If local SearXNG returned empty or failed, fallback to DuckDuckGo
        ddg_results = await self.search_duckduckgo_fallback(query, language=language)
        if ddg_results:
            return ddg_results

        # 2. If weather query, fallback to Open-Meteo
        weather_results = await self.search_live_weather_fallback(query)
        if weather_results:
            return weather_results

        # 3. Fallback to Wikipedia trusted encyclopedic search
        return await self.search_wikipedia_fallback(query, language=language)

    async def fetch_page_content(self, url: str) -> str:
        """Fetch and extract plain text from an individual web page with strict 1.5s timeout and SSRF check."""
        if not self.is_safe_url(url):
            return ""

        headers = {"User-Agent": self.user_agent}
        try:
            async with httpx.AsyncClient(timeout=1.5, follow_redirects=True) as client:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 200 and "text/html" in resp.headers.get("content-type", ""):
                    return self.clean_html_content(resp.text[:100000])  # Cap at 100KB
        except Exception:
            pass
        return ""

    async def search_and_extract(
        self,
        query: str,
        language: str = "en",
        top_k: int = 3,
    ) -> List[SearchResult]:
        """Execute fast web search pipeline using high-density snippets and selective page extraction."""
        t0 = time.perf_counter()
        raw_results = await self.search_raw(query, language=language)

        if not raw_results:
            return []

        # 1. Select top valid URLs and evaluate source trust
        valid_items = []
        for item in raw_results[: self.max_results]:
            url = item.get("url", "")
            if url and self.is_safe_url(url):
                valid_items.append(item)

        if not valid_items:
            return []

        # 2. Build candidate list from rich search snippets with source trust scoring
        extracted_candidates: List[SearchResult] = []
        candidate_idx = 0

        for item in valid_items:
            url = item.get("url", "")
            parsed_domain = urllib.parse.urlparse(url).netloc
            trust_level, trust_score = classify_source_trust(parsed_domain)
            title = item.get("title", "")
            snippet = item.get("content") or item.get("snippet", "")

            if snippet and len(snippet) > 20:
                candidate_idx += 1
                meta = DocumentMetadata(
                    doc_id=f"web_{candidate_idx}",
                    chunk_index=0,
                    language=language,
                    source=f"web:{parsed_domain}",
                    title=title,
                    extra={
                        "url": url,
                        "domain": parsed_domain,
                        "snippet": snippet,
                        "trust_level": trust_level,
                        "trust_score": trust_score,
                    },
                )
                initial_score = round(0.80 * trust_score, 4)
                extracted_candidates.append(
                    SearchResult(
                        id=f"web_chunk_{candidate_idx}",
                        text=f"{snippet}",
                        score=initial_score,
                        rank=candidate_idx,
                        source="web",
                        metadata=meta,
                    )
                )

        # 3. If snippets are too short, fetch top page
        if len(extracted_candidates) < top_k and valid_items:
            page_tasks = [self.fetch_page_content(item["url"]) for item in valid_items[:2]]
            try:
                page_texts = await asyncio.wait_for(asyncio.gather(*page_tasks), timeout=2.0)
                for idx, page_text in enumerate(page_texts):
                    if page_text:
                        passages = self.chunk_extracted_text(page_text, chunk_size=300, chunk_overlap=50)
                        item = valid_items[idx]
                        url = item.get("url", "")
                        parsed_domain = urllib.parse.urlparse(url).netloc
                        trust_level, trust_score = classify_source_trust(parsed_domain)
                        title = item.get("title", "")
                        for p in passages[:3]:
                            candidate_idx += 1
                            meta = DocumentMetadata(
                                doc_id=f"web_{candidate_idx}",
                                chunk_index=candidate_idx,
                                language=language,
                                source=f"web:{parsed_domain}",
                                title=title,
                                extra={
                                    "url": url,
                                    "domain": parsed_domain,
                                    "snippet": p[:200],
                                    "trust_level": trust_level,
                                    "trust_score": trust_score,
                                },
                            )
                            extracted_candidates.append(
                                SearchResult(
                                    id=f"web_chunk_{candidate_idx}",
                                    text=p,
                                    score=round(0.70 * trust_score, 4),
                                    rank=candidate_idx,
                                    source="web",
                                    metadata=meta,
                                )
                            )
            except Exception:
                pass

        if not extracted_candidates:
            return []

        # 4. Rerank web passages against query
        reranker = self._get_reranker()
        reranked = await reranker.rerank(
            query=query, candidates=extracted_candidates, top_k=top_k
        )

        logger.info(
            f"SearXNG/DDG/Wiki web extraction for '{query}' returned {len(reranked)} reranked passages in {(time.perf_counter() - t0)*1000.0:.1f}ms."
        )
        return reranked
