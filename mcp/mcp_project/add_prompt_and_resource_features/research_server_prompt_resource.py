"""
Set up env and test your server 
- cd to project folder and uv init
- uv venv and source .venv/bin/activate (create virtual env and activate it)
- uv add mcp arxiv (install dependencies)
- npx @modelcontextprotocol/inspector uv run research_server.py (launch the mcp inspector)

To do : Create an MCP research server that exposes two tools
"""


import arxiv
import json
import os
from typing import List
from mcp.server.mcpserver import MCPServer


PAPER_DIR = "papers"

# Initialize FastMCP server
# mcp = MCPServer("research")
mcp = MCPServer("research") # stateful server , maintains session state

@mcp.tool()
def search_papers(topic: str, max_results: int = 5) -> List[str]:
    """
    Search for papers on arXiv based on a topic and store their information.
    
    Args:
        topic: The topic to search for
        max_results: Maximum number of results to retrieve (default: 5)
        
    Returns:
        List of paper IDs found in the search
    """
    
    # Use arxiv to find the papers 
    client = arxiv.Client()

    # Search for the most relevant articles matching the queried topic
    search = arxiv.Search(
        query = topic,
        max_results = max_results,
        sort_by = arxiv.SortCriterion.Relevance
    )

    papers = client.results(search)
    
    # Create directory for this topic
    path = os.path.join(PAPER_DIR, topic.lower().replace(" ", "_"))
    os.makedirs(path, exist_ok=True)
    
    file_path = os.path.join(path, "papers_info.json")

    # Try to load existing papers info
    try:
        with open(file_path, "r") as json_file:
            papers_info = json.load(json_file)
    except (FileNotFoundError, json.JSONDecodeError):
        papers_info = {}

    # Process each paper and add to papers_info  
    paper_ids = []
    for paper in papers:
        paper_ids.append(paper.get_short_id())
        paper_info = {
            'title': paper.title,
            'authors': [author.name for author in paper.authors],
            'summary': paper.summary,
            'pdf_url': paper.pdf_url,
            'published': str(paper.published.date())
        }
        papers_info[paper.get_short_id()] = paper_info
    
    # Save updated papers_info to json file
    with open(file_path, "w") as json_file:
        json.dump(papers_info, json_file, indent=2)
    
    print(f"Results are saved in: {file_path}")
    
    return paper_ids

@mcp.tool()
def extract_info(paper_id: str) -> str:
    """
    Search for information about a specific paper across all topic directories.
    
    Args:
        paper_id: The ID of the paper to look for
        
    Returns:
        JSON string with paper information if found, error message if not found
    """
 
    for item in os.listdir(PAPER_DIR):
        item_path = os.path.join(PAPER_DIR, item)
        if os.path.isdir(item_path):
            file_path = os.path.join(item_path, "papers_info.json")
            if os.path.isfile(file_path):
                try:
                    with open(file_path, "r") as json_file:
                        papers_info = json.load(json_file)
                        if paper_id in papers_info:
                            return json.dumps(papers_info[paper_id], indent=2)
                except (FileNotFoundError, json.JSONDecodeError) as e:
                    print(f"Error reading {file_path}: {str(e)}")
                    continue
    
    return f"There's no saved information related to paper {paper_id}."

"""
Resources are read-only data that an MCP server can expose to the LLM application. Resources are similar to GET 
endpoints in a REST API - they provide data but shouldn't perform significant computation or have side effects. 
For example, the resource can be a list of folders within a directory or the content of a file within a folder. 
Here, the MCP server provides two resources:

list of available topic folders under the papers directory;
the papers' information stored under a topic folder.
"""

# static url = represents list of available topics
@mcp.resource("papers://folders")
def get_available_folders() -> str:
    """
    List all available topic folders in the papers directory.
    This resource provides a simple list of all available topic folders.
    """
    folders = []

    # Get all topic dirs
    if os.path.exists(PAPER_DIR):
        for topic_dir in os.listdir(PAPER_DIR):
            topic_path = os.path.join(PAPER_DIR, topic_dir)
            if os.path.isdir(topic_path):
                papers_file = os.path.join(topic_path, "papers_info.json")
                if os.path.exists(papers_file):
                    folders.append(topic_dir)

    # Create a simple markdown list
    content = " Available Topics\n\n"
    if folders:
        for folder in folders:
            content += f"- {folder}\n"
        content += f"\nUse @{folder} to access papers in that topic.\n"
    else:
        content += "No topics found.\n"

    return content

# # dynamic url = represents the papers' information under the topic specified by the client during runtime
@mcp.resource("papers://{topic}")
def get_topic_papers(topic: str) -> str:
    """Get detailed information about papers on a specific topic.
    
    Args:
        topic: The research topic to retrieve papers for
    
    """
    topic_dir = topic.lower().replace(" ", "_")
    papers_file = os.path.join(PAPER_DIR, topic_dir, "papers_info.json")

    if not os.path.exists(papers_file):
        return f"# No papers found for topic: {topic}\n\nTry searching for papers on this topic first."

    try:
        with open(papers_file, "r") as f:
            papers_data = json.load(f)

            # create markdown content with paper details
            content = f"# Papers on {topic.replace('_', '').title()}\n\n"
            content += f"Total papers: {len(papers_data)}\n\n"

            for paper_id, paper_info in papers_data.items():
                content += f"## {paper_info['title']}\n"
                content += f"- **Paper ID**: {paper_id}\n"
                content += f"- **Authors**: {', '.join(paper_info['authors'])}\n"
                content += f"- **Published**: {paper_info['published']}\n"
                content += f"- **PDF URL**: [{paper_info['pdf_url']}]({paper_info['pdf_url']})\n\n"
                content += f"### Summary\n{paper_info['summary'][:500]}...\n\n"
                content += "---\n\n"

            return content
    except json.JSONDecodeError:
        return f"# Error reading papers data for {topic}\n\nThe papers data file is corrupted."

"""
Prompt Template : 
Server can also provide a prompt template. You can define this feature in the MCP server using the decorator
@mcp.prompt() as shown in the code snippet below. MCP will use generate_search_prompt as the prompt name, 
infer the prompt arguments from the function's argument and the prompt's description from the doc string.

"""
@mcp.prompt()
def generate_search_prompt(topic: str, num_papers: int = 5) -> str:
    """Generate a prompt for AI agent to find and discuss academic papers on a specific topic."""
    
    return f"""Search for {num_papers} academic papers about '{topic}' using the search_papers tool. 
    Follow these instructions:
    1. First, search for papers using search_papers(topic='{topic}', max_results={num_papers})
    2. For each paper found, extract and organize the following information:
       - Paper title
       - Authors
       - Publication date
       - Brief summary of the key findings
       - Main contributions or innovations
       - Methodologies used
       - Relevance to the topic '{topic}'
    
    3. Provide a comprehensive summary that includes:
       - Overview of the current state of research in '{topic}'
       - Common themes and trends across the papers
       - Key research gaps or areas for future investigation
       - Most impactful or influential papers in this area
    
    4. Organize your findings in a clear, structured format with headings and bullet points for easy readability.
    
    Please present both detailed information about each paper and a high-level synthesis of the research landscape in {topic}.



"""


if __name__ == "__main__":
    # Initialize and run the server locally using stdio
    # mcp.run(transport='stdio')
    # remote server, use sse or Streamable HTTP
    """
    A server using the stdio transport is launched as a subprocess by the MCP client. On the other hand, a remote server is an 
    independent processes running separately from the client and needs to be already running before the MCP client connects to it.
    """
    #mcp.run(transport='streamable-http')

    # added to deploy the app on Render 
    mcp.run(
        transport='streamable-http',
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        )