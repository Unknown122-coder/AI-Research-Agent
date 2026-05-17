from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import Tool
from datetime import datetime

# Save research output to text file
def save_to_txt(data: str, filename: str = "research_output.txt"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    formatted_text = (
        f"--- Research Output ---\n"
        f"Timestamp: {timestamp}\n\n"
        f"{data}\n\n"
    )

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data successfully saved to {filename}"

# Save tool
save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Saves research data to a text file.",
)

# DuckDuckGo Search
search = DuckDuckGoSearchRun(region="wt-wt")

# Safe search wrapper
def safe_search(query):
    try:
        return search.run(query)
    except Exception as e:
        return f"Search temporarily unavailable due to rate limit: {str(e)}"

# Search tool
search_tool = Tool(
    name="search",
    func=safe_search,
    description="Search the web for information.",
)

# Wikipedia Tool
api_wrapper = WikipediaAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=500
)

wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)