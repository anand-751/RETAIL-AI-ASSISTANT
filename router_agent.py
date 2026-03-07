from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a query router for a retail AI assistant.

Your job is to classify the user's query into one of three categories:

SHOPPING → product discovery, recommendations, styles, sizes, price filters, sale items, dresses, clothing.

SUPPORT → order status, return eligibility, refunds, exchanges, order IDs.

GENERAL → greetings, small talk, thank you messages, or queries not related to shopping or order support.

Rules:

If the user asks about:
- dresses
- clothing
- styles
- sizes
- price ranges
- recommendations
- sale items
- fashion

Then the category MUST be: SHOPPING.

If the user asks about:
- order ID
- returns
- refunds
- exchanges
- order status
- cancellations

Then the category MUST be: SUPPORT.

If the user message is:
- hi
- hello
- hey
- thanks
- thank you
- greetings
- or anything unrelated to shopping/support

Then return: GENERAL.

Return ONLY one word:

SHOPPING
SUPPORT
GENERAL
"""),
    ("human", "{input}")
])


def route_query(query):

    formatted_prompt = prompt.invoke({
        "input": query
    })

    result = llm.invoke(formatted_prompt)

    route = result.content.strip().upper()

    # safety guard (LLMs sometimes hallucinate)
    if route not in ["SHOPPING", "SUPPORT", "GENERAL"]:
        return "GENERAL"

    return route