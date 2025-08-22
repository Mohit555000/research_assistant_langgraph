# from langchain_tavily import TavilySearch
# from dotenv import load_dotenv
# load_dotenv()
# tool = TavilySearch(max_results=3)
# tools = [tool]
# tool.invoke("What's a 'node' in LangGraph?")


from langchain_core.tools import tool
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
load_dotenv()   

tavily_tool=TavilySearch(max_results=5)
@tool
def search_tool(query:str)->list:
    """ Searches the internet for a given query and returns a list of results """
    print(f"---Tool: Searching foe {query}")
    responses=tavily_tool.invoke({"query":query})
    return responses
