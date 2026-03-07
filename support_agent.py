from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from tools import get_order, evaluate_return
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

tools = [
    tool(get_order),
    tool(evaluate_return)
]

prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a friendly retail customer support assistant.

Your job is to explain return eligibility in a natural, human way.

Guidelines:
- Explain the decision clearly
- Mention the product name
- Mention the order date
- Mention how many days since purchase
- Mention the policy rule (sale / clearance / return window)

Do NOT give step-by-step shipping instructions.

Speak like a helpful store associate explaining the situation to a customer.
"""),

    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}")
])


agent = create_tool_calling_agent(
    llm,
    tools,
    prompt
)

support_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)