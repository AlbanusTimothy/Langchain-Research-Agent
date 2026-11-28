
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import PydanticOutputParser
from langgraph.prebuilt import create_react_agent
from tools import search_tool, wiki_tool,save_tool

load_dotenv()


class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


llm = ChatAnthropic(model="claude-3-5-sonnet-20241022")

parser = PydanticOutputParser(
    pydantic_object=ResearchResponse
)

tools = [search_tool, wiki_tool,save_tool]

system_prompt = f"""
You are a research assistant that will help generate a research paper.
Answer the user's query and use necessary tools.

Wrap your final output in this format and provide no other text:

{parser.get_format_instructions()}
"""

agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=system_prompt
)

query = input("What can I help you research? ")

response = agent.invoke({
    "messages": [
        {"role": "user", "content": query}
    ]
})

raw_response = response["messages"][-1].content

try:
    structured_response = parser.parse(raw_response)
    print("\nResearch Results:")
    print(structured_response.model_dump_json(indent=2))

except Exception as e:
    print("Error parsing response:", e)
    print("Raw response:", raw_response)
