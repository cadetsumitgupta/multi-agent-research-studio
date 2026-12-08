import os
import re
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.tools import tool
import requests
from rich import print
from tavily import TavilyClient

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def web_search(query: str) -> str:
  """Search the web for recent and reliable information on a topic using plain keyword terms. Return title, URLs and snippets."""
  cleaned_query = re.sub(r"\bsite:\S+", "", query).strip()

  if not cleaned_query:
    cleaned_query = " ".join(re.findall(r"[a-zA-Z0-9\s]+", query)).strip()

  if not cleaned_query:
    return "Please provide plain keyword search terms without relying only on site: operators."

  results = tavily.search(query=cleaned_query, max_results=5)

  out = []
  for r in results.get("results", []):
    out.append(
        f"Title: {r.get('title', 'No title')}\n"
        f"URL: {r.get('url', '')}\n"
        f"Snippet: {r.get('content', '')[:300]}\n"
    )
  return "\n---\n".join(out) if out else "No search results found."


@tool
def scrape_url(url: str) -> str:
  """Scrape and return clean text content from a given URL for deeper reading."""
  try:
    resp = requests.get(
        url, timeout=8, headers={"User-Agent": "Mozilla/5.0"}
    )
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
      tag.decompose()
    return soup.get_text(separator=" ", strip=True)[:3000]
  except Exception as e:
    return f"Could not scrape URL: {str(e)}"


if __name__ == "__main__":
  result = scrape_url.invoke(
      "https://hianimes.se/watch/the-future-diary-episode-7-24ima3-2540"
  )
  print(result)