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