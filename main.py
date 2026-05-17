from dotenv import load_dotenv
import os

from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor

from tools import wiki_tool, save_tool

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    streaming=False
)

# Structured response model
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

# Prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are an AI research assistant that helps users generate research summaries.

Use the available tools whenever necessary to gather accurate information.

For every user query:
- Research the topic thoroughly
- Summarize the findings clearly
- Mention relevant sources
- Mention which tools were used

Provide a clean and well-structured final response.
"""
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
)

# Tools list
tools = [wiki_tool, save_tool]

# Create agent
agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

# Create executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=False
)

# User input
query = input("What can I help you research? ")

# Execute agent
raw_response = agent_executor.invoke({"query": query})

# Get output
output = raw_response.get("output")

# Display output
print("\n--- Research Result ---\n")
print(output)

# Save output to file
with open("research_output.txt", "a", encoding="utf-8") as file:
    file.write("\n\n============================\n")
    file.write(output)

print("\nResearch successfully saved to research_output.txt")