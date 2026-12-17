from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from pathlib import Path
from dotenv import load_dotenv
from rich import print

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

tavily = TavilyClient(api_key =os.getenv("TAVILY_API_KEY"))
@tool
def web_search(query :str)-> str:
    """search the web for recent and reliable imformation on a 
      a topic . Return titles ,URLS and snippits.   """
    results = tavily.search(query = query,max_results  = 5)
    out = []
    for r in results['results']:
        out.append(
         f"Title: {r['title']}\n URL :{r['url']}\n Score: {r['score']} \n Snippet: {r['content'][:300]}\n"
        )
    return '\n--------\n'.join(out)
@tool
def scrape_url(url: str) -> str:
    """scrape and return clean text content from a given url for deeper reading"""
    try:
        resp = requests.get(url,timeout=8,headers={'User-Agent':'Mozilla/5.0'})
        soup = BeautifulSoup(resp.text,'html.parser')
        for tag in soup({'script','style','nav','footer'}):
            tag.decompose()
        return soup.get_text(separator=' ',strip = True)[:3000]
    except Exception as e:
        return f"Could not scrape URL :{str(e)}"
