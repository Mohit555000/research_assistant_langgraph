# from langchain_core.prompts import ChatPromptTemplate
# from typing_extensions import TypedDict
# from openai import OpenAI
# from dotenv import load_dotenv
# from langgraph.graph import StateGraph, START, END
# from typing import Literal
# from pydantic import BaseModel
# from tools import search_tool
# load_dotenv()

# llm=OpenAI() 

# class State(TypedDict):
#     topic:str | None  #The initial question
#     research_plan:str | None #The plan created by the planner
#     search_results:str | None #List of searcg results from the Searcher
#     draft_report:str | None #The report written by the writer
#     critique:str | None #the feedback from the Critic



# def planner(state:State):
#     """ Generates a research plan based on user's topic"""
#     print("-----Agent: Planner-----")
#     topic=state["topic"]
#     #Prompt to guid the LLM
#     prompt=ChatPromptTemplate.from_template(
#         "You are an expert researcher and project planner. Your job is to create a "
#         "clear, concise and actionable step-by-step research plan for the given topic."
#         "This plan will be used by another agent to perform web searches. \n\n"
#         f"Topic: {topic}"
#     )
#     chain=prompt | llm
#     research_plan=chain.invoke({"topic":topic})
#     state["research_plan"]=research_plan.content
#     return state

# def searcher(state:State):
#     """ Searches the web based on the  research_plan """
#     print("----- AGENT: search-----")
#     plan=state["research_plan"]
#     #Use the search tool to find the information from internet
#     search_results=search_tool.invoke(plan)
#     state["search_results"]=search_results
#     return state

# def writer(state:State):
#     """
#     Writes a draft report based on the search results.
#     If a critique exists, it revises the report based on the feedback.
#     """
#     print("-----AGENT: writer-----")
#     search_results=state["search_results"]
#     critique=state["critique"]
#     # Create a prompt for the writer
#     # It can handle both the initial draft and revisions
#     prompt_template = (
#         "You are an expert report writer. Your task is to write a clear, concise, and comprehensive report "
#         "based on the provided search results.\n\n"
#         f"Search Results:\n{search_results}\n\n"
#     )
#     # If there is a critique, add instructions to revise the report
#     if critique:
#         prompt_template += (
#             "A previous version of your report was reviewed. You must now revise the report based on the following critique:\n"
#             f"Critique:\n{critique}\n\n"
#             "Please produce a new, improved version of the report."
#         )
#     prompt = ChatPromptTemplate.from_template(prompt_template)
#      # Create the chain and invoke it
#     chain = prompt | llm
#     report = chain.invoke({
#         "search_results": search_results,
#         "critique": critique if critique else "" # Pass critique if it exists
#     })
#     state["draft_report"]=report.content
#     return state

# def critic(state:State):
#     print("☢️----Agent Critic-----")
#     draft_report=state["draft_report"]
#     #Prompt for critic to analyze whether it is good or bad
#     prompt=ChatPromptTemplate.from_template(
#         #Setting the Persona: Tells the LLM its job
#         "You are an expert quality assurance editor and critic. Your job is to review the following report."
#         # 2. Sets the Criteria: Tells the LLM what to look for.
#         "Is the report comprehensive? Is it well-written? Does it fully answer the original topic?"
#         # 3. Sets the Output Format (THE MOST IMPORTANT PART):
#         # This gives the LLM explicit instructions on how to respond.
#         "If the report is good and complete, respond with the single word 'APPROVED'. "
#         "Otherwise, if the report needs changes, provide clear feedback on what must be improved."

#         "\n\nReport to Review:\n{report}"
#     )
#     chain=prompt | llm
#     critique_agent_response=chain.invoke({"report":draft_report})
#     print(f"☢️critique_agent_response - {critique_agent_response}")
#     state["critique"]=critique_agent_response.content
#     return state
# def route_query(state:State)->Literal["writer",END]:
#     critique=state["critique"]
#     if "APPROVED" in critique.upper():
#         return END
#     else:
#         return 'writer'


# graph_builder=StateGraph(State)
# #defining nodes

# graph_builder.add_node("planner",planner)
# graph_builder.add_node("searcher",searcher)
# graph_builder.add_node("writer",writer)
# graph_builder.add_node("critic",critic)

# #defining edges

# graph_builder.add_edge(START,"planner")
# graph_builder.add_edge("planner","searcher")
# graph_builder.add_edge("searcher","writer")
# graph_builder.add_edge("writer","critic")
# graph_builder.add_conditional_edges("critic",route_query)

# graph=graph_builder.compile()

# def main():
#     user_query=input("> ")

#     _state={
#         "topic":user_query,
#         "research_plan":None,
#         "search_results":None,
#         "draft_report":None,
#         "critique":None
#     }

#     response=graph.invoke(_state)
#     print(response)

# main()
# -------------------------


# agent.py

from langchain_core.prompts import ChatPromptTemplate
from typing import TypedDict, List, Literal
from langchain_openai import ChatOpenAI  # CHANGED: Using the LangChain compatible client
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from tools import search_tool

load_dotenv()

# CHANGED: Initializing the correct LLM client for LangChain
llm = ChatOpenAI(model="gpt-4.1-mini")

class State(TypedDict):
    topic: str | None
    research_plan: str | None
    search_results: List[dict] | None  # CHANGED: Type hint should be a list of dicts
    draft_report: str | None
    critique: str | None

def planner(state: State):
    print("-----Agent: Planner-----")
    topic = state["topic"]
    
    # CHANGED: Using proper template variables, not f-strings
    prompt = ChatPromptTemplate.from_template(
        "You are an expert researcher. Your job is to generate a single, concise, and effective web search query under 400 characters"
        "to gather information on the given topic. The query should be optimized for a search engine.\n\n"
        "Topic: {topic}"
    )
    chain = prompt | llm
    research_plan_response = chain.invoke({"topic": topic})

    # CHANGED: Return only the new value in a dictionary
    return {"research_plan": research_plan_response.content}

def searcher(state: State):
    print("----- AGENT: Searcher-----")
    plan = state["research_plan"]

    # CHANGED: The tool's invoke method expects a dictionary
    search_results = search_tool.invoke({"query": plan})

    # CHANGED: Return only the new value in a dictionary
    return {"search_results": search_results}

def writer(state: State):
    print("-----AGENT: Writer-----")
    search_results = state["search_results"]
    
    # CHANGED: Use .get() for safety, it won't crash on the first run
    critique = state.get("critique")
    
    prompt_template_str = (
        "You are an expert report writer. Your task is to write a clear, concise, and comprehensive report "
        "based on the provided search results.\n\n"
        "Search Results:\n{search_results}\n\n"
    )

    if critique:
        prompt_template_str += (
            "A previous version of your report was reviewed. You must now revise the report based on the following critique:\n"
            "Critique:\n{critique}\n\n"
            "Please produce a new, improved version of the report."
        )

    # CHANGED: Using proper template variables
    prompt = ChatPromptTemplate.from_template(prompt_template_str)
    chain = prompt | llm
    report_response = chain.invoke({
        "search_results": search_results,
        "critique": critique if critique else ""
    })
    
    # CHANGED: Return only the new value in a dictionary
    return {"draft_report": report_response.content}

def critic(state: State):
    print("☢️----Agent Critic-----")
    draft_report = state["draft_report"]
    
    prompt = ChatPromptTemplate.from_template(
        "You are an expert quality assurance editor and critic. Your job is to review the following report."
        "Is the report comprehensive? Is it well-written? Does it fully answer the original topic?"
        "If the report is good and complete, respond with the single word 'APPROVED'. "
        "Otherwise, if the report needs changes, provide clear feedback on what must be improved."
        "\n\nReport to Review:\n{report}"
    )
    chain = prompt | llm
    critique_response = chain.invoke({"report": draft_report})
    print(f"☢️ Critique Response: {critique_response.content}")
    
    # CHANGED: Return only the new value in a dictionary
    return {"critique": critique_response.content}

def route_query(state: State) -> Literal["Writer", "end"]:
    print("---ROUTING---")
    critique = state["critique"]
    if "APPROVED" in critique.upper():
        return "end"
    else:
        return "Writer" # CHANGED: Capitalized to match node name

# --- Graph Building ---
graph_builder = StateGraph(State)

graph_builder.add_node("planner", planner)
graph_builder.add_node("searcher", searcher)
graph_builder.add_node("Writer", writer) # CHANGED: Capitalized to match router output
graph_builder.add_node("critic", critic)

graph_builder.set_entry_point("planner") # CHANGED: A more explicit way to set start
graph_builder.add_edge("planner", "searcher")
graph_builder.add_edge("searcher", "Writer") # CHANGED: Capitalized
graph_builder.add_edge("Writer", "critic") # CHANGED: Capitalized

# CHANGED: This is the correct syntax for conditional edges
graph_builder.add_conditional_edges(
    "critic",
    route_query,
    {
        "Writer": "Writer", # If router returns "Writer", go to "Writer" node
        "end": END,         # If router returns "end", go to END
    }
)

graph = graph_builder.compile()

# You can visualize the graph with this line (requires `pip install Pillow`)
# from IPython.display import Image
# Image(graph.get_graph().draw_png())

def main():
    topic = input("Enter the research topic: ")

    initial_state = {"topic": topic}

    # Use stream to see the output of each step
    for output in graph.stream(initial_state, stream_mode="values"):
        print("---Current State---")
        # .pop() is to avoid re-printing large search results every time
        output.pop("search_results", None) 
        print(output)
        print("\n" + "="*40 + "\n")

if __name__ == "__main__":
    main()






