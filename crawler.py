import asyncio
from urllib.parse import urljoin, urlparse

from crawl4ai import AsyncWebCrawler, CrawlerRunConfig, CacheMode

START_URL = "https://scikit-learn.org/0.21/documentation.html"
BASE_DOMAIN = "https://scikit-learn.org"
DOCS_PATH_PREFIX = "/0.21/"
OUTPUT_FILE = "docs.txt"
MAX_PAGES = 40


def get_markdown_text(result) -> str:
    if not result.success or not result.markdown:
        return ""
    md = result.markdown
    if hasattr(md, "raw_markdown"):
        return md.raw_markdown or ""
    return md if isinstance(md, str) else ""


def is_doc_url(full_url: str) -> bool:
    parsed = urlparse(full_url)
    base_parsed = urlparse(BASE_DOMAIN)
    if parsed.netloc != base_parsed.netloc:
        return False
    return parsed.path.startswith(DOCS_PATH_PREFIX)


async def main():
    config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)
    urls_to_crawl = [START_URL]

    async with AsyncWebCrawler() as crawler:
        index_result = await crawler.arun(START_URL, config=config)
        if index_result.success and index_result.links:
            internal = index_result.links.get("internal", [])
            seen = {START_URL}
            for link in internal:
                href = link.get("href") if isinstance(link, dict) else getattr(link, "href", None)
                if not href or str(href).strip().startswith("#"):
                    continue
                full = urljoin(START_URL, str(href).strip())
                full = full.split("#")[0].rstrip("/") or full
                if full not in seen and is_doc_url(full):
                    seen.add(full)
                    urls_to_crawl.append(full)
                    if len(urls_to_crawl) >= MAX_PAGES:
                        break

        parts = []
        parts.append(get_markdown_text(index_result))
        extra_urls = [u for u in urls_to_crawl if u != START_URL]
        if extra_urls:
            results = await crawler.arun_many(extra_urls, config=config)
            for r in results:
                parts.append(get_markdown_text(r))
        text = "\n\n".join(p.strip() for p in parts if p.strip())

    if not text.strip():
        text = "No content extracted from the documentation."

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved {len(text)} characters to {OUTPUT_FILE} from {len(urls_to_crawl)} page(s).")


if __name__ == "__main__":
    asyncio.run(main())
