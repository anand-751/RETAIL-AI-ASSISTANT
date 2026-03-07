import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "products.csv")


def load_categories():

    if not os.path.exists(DATA_PATH):
        return []

    df = pd.read_csv(DATA_PATH)

    tags = set()

    for tag_string in df["tags"].dropna():
        for t in str(tag_string).split(","):
            tags.add(t.strip())

    return sorted(tags)


CATEGORIES = load_categories()


# --------------------------
# GREETING
# --------------------------

def is_greeting(text):

    greetings = ["hi", "hello", "hey", "hii", "good morning", "good evening"]

    text = text.lower()

    return any(g in text for g in greetings)


# --------------------------
# SUPPORT DETECTION
# --------------------------

def is_support_query(text):

    support_keywords = [
        "return",
        "refund",
        "order",
        "cancel",
        "exchange"
    ]

    text = text.lower()

    return any(k in text for k in support_keywords)


# --------------------------
# SHOPPING DETECTION
# --------------------------

def is_shopping_query(text):

    shopping_keywords = [
        "dress",
        "recommend",
        "show",
        "suggest",
        "price",
        "size",
        "under",
        "category"
    ]

    text = text.lower()

    return any(k in text for k in shopping_keywords)


# --------------------------
# HEADSTART MESSAGE
# --------------------------

def generate_headstart_message():

    if not CATEGORIES:
        return """
Hi! 👋 Welcome to our store.

I can help you with:
• Product recommendations
• Order returns or refunds
"""

    categories_text = ", ".join(CATEGORIES[:8])

    return f"""
Hi! 👋 Welcome to our store.

I can help you with:

🛍 Product recommendations
📦 Order returns or refunds

Popular categories:
{categories_text}

Try asking:
• Show me dresses under $300
• Recommend modest dresses
• Dresses for prom
• Return order 0100
"""