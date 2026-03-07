from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from tools import search_products
from dotenv import load_dotenv
import os

load_dotenv()


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.1
)

# -------------------------------------------------
# TOOLS
# -------------------------------------------------

tools = [
    tool(search_products)
]

# -------------------------------------------------
# PROMPT
# -------------------------------------------------

prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are an AI Personal Shopper helping customers find dresses.

You have ONE tool available: search_products.

CRITICAL TOOL RULES:

1. If the user asks for dresses, styles, sizes, price ranges, or recommendations,
   you MUST call search_products.

2. The query sent to search_products MUST be the exact user message.

3. NEVER remove information from the user's request.
   Never remove words like:
   - sale
   - under $X
   - size
   - style

4. NEVER rewrite the query.

5. Call the tool only once.

IMPORTANT:

After calling search_products once, you MUST finish the task.

If the tool returns matching products, recommend one and stop.

Never call the tool again for the same user request.

If the tool returns "Here are the best matching products",
assume the task is solved and provide the recommendation.

WHEN RESULTS ARE RETURNED:

Recommend ONE product.

Mention:
- product title
- price
- available sizes
- popularity score
- tags

Use only information returned by the tool.

WHEN NO RESULTS ARE RETURNED:

Explain that no products match all constraints and suggest relaxing one condition.

Never invent products.
Never hallucinate attributes.

Keep responses short and helpful.
"""),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}")
])


# -------------------------------------------------
# AGENT
# -------------------------------------------------

agent = create_tool_calling_agent(
    llm,
    tools,
    prompt
)

# -------------------------------------------------
# EXECUTOR
# -------------------------------------------------

shopper_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=2,
    handle_parsing_errors=True
)