import re
import ast
from datetime import datetime
from typing import List, Dict

from data_loader import get_products, get_orders

TODAY = datetime.now()

LAST_SEARCH_RESULTS = []

# -------------------------------------------------
# Helper Functions
# -------------------------------------------------

def _normalize_sizes_field(s: str) -> List[str]:

    if not s:
        return []

    s = str(s).replace("|", ",")
    parts = re.split(r"[,;\s]+", s)

    return [p.strip() for p in parts if p.strip()]


def _parse_stock_dict(stock_field: str) -> Dict[str, int]:

    if not stock_field:
        return {}

    try:
        stock = ast.literal_eval(stock_field)
        return {str(k): int(v) for k, v in stock.items()}
    except Exception:
        return {}


def _extract_price_limit(query: str):

    query = query.lower()

    m = re.search(r"(?:under|below|<=|<)\s*\$?\s*(\d+)", query)

    if m:
        return float(m.group(1))

    return None


def _extract_size(query: str):

    query = query.lower()

    m = re.search(r"size\s*(\d+)", query)

    if m:
        return m.group(1)

    return None


def _extract_tags(query: str):

    df = get_products()

    all_tags = set()

    for tags in df["tags"].dropna():
        for tag in str(tags).split(","):
            all_tags.add(tag.strip().lower())

    query = query.lower()

    matched = []

    for tag in all_tags:
        if tag in query:
            matched.append(tag)

    # synonym handling
    if "elegant" in query and "evening" in all_tags:
        matched.append("evening")

    return matched


# -------------------------------------------------
# PRODUCT SEARCH TOOL
# -------------------------------------------------

def search_products(query: str):
    """
    Search products using natural language constraints.
    Supports price, size, tags and sale filters.

    If no results are found under the requested price,
    the tool will automatically expand to the lowest
    available matching products and inform the user.
    """

    global LAST_SEARCH_RESULTS

    df = get_products()

    query_lower = query.lower()

    price_limit = _extract_price_limit(query)
    size = _extract_size(query)
    tags = _extract_tags(query)

    # Detect unknown theme queries
    if not tags:
        words = re.findall(r"[a-zA-Z]+", query.lower())

        known_words = {
            "dress","dresses","size","under","sale","modest",
            "lace","fitted","flowy","cocktail","bridal",
            "prom","evening","sparkle","minimal","sleeve"
        }

        unknown_words = [w for w in words if w not in known_words]

        if unknown_words:
            return (
                f"I couldn't find any products matching the style "
                f"'{unknown_words[0]}'.\n\n"
                "You could try styles like:\n"
                "- lace\n"
                "- modest\n"
                "- cocktail\n"
                "- evening"
            )

    sale_required = "sale" in query_lower

    results = []

    for _, row in df.iterrows():

        price = float(row["price"])

        sizes = _normalize_sizes_field(row["sizes_available"])

        stock = _parse_stock_dict(row["stock_per_size"])

        product_tags = str(row["tags"]).lower()

        if price_limit and price > price_limit:
            continue

        if size:
            if size not in sizes:
                continue
            if stock.get(size, 0) == 0:
                continue

        if tags:
            if not all(tag in product_tags for tag in tags):
                continue

        if sale_required and not bool(row["is_sale"]):
            continue

        results.append({
            "product_id": row["product_id"],
            "title": row["title"],
            "vendor": row["vendor"],
            "price": price,
            "sizes": sizes,
            "score": row["bestseller_score"],
            "tags": row["tags"]
        })

    results = sorted(results, key=lambda x: x["score"], reverse=True)

    if results:

        results = results[:5]
        LAST_SEARCH_RESULTS = results

        output = "Here are the best matching products:\n\n"

        for r in results:

            output += (
                f"Product ID: {r['product_id']}\n"
                f"Title: {r['title']}\n"
                f"Vendor: {r['vendor']}\n"
                f"Price: ${r['price']}\n"
                f"Available Sizes: {', '.join(r['sizes'])}\n"
                f"Popularity Score: {r['score']}\n"
                f"Tags: {r['tags']}\n\n"
            )

        return output

    # --------------------------
    # RELAX PRICE RANGE
    # --------------------------

    if price_limit:

        relaxed_results = []

        for _, row in df.iterrows():

            price = float(row["price"])

            sizes = _normalize_sizes_field(row["sizes_available"])

            stock = _parse_stock_dict(row["stock_per_size"])

            product_tags = str(row["tags"]).lower()

            if size:
                if size not in sizes:
                    continue
                if stock.get(size, 0) == 0:
                    continue

            if tags:
                if not all(tag in product_tags for tag in tags):
                    continue

            if sale_required and not bool(row["is_sale"]):
                continue

            relaxed_results.append({
                "product_id": row["product_id"],
                "title": row["title"],
                "vendor": row["vendor"],
                "price": price,
                "sizes": sizes,
                "score": row["bestseller_score"],
                "tags": row["tags"]
            })

        relaxed_results = sorted(relaxed_results, key=lambda x: x["price"])

        if relaxed_results:

            lowest_price = relaxed_results[0]["price"]

            relaxed_results = sorted(relaxed_results, key=lambda x: x["score"], reverse=True)[:5]

            LAST_SEARCH_RESULTS = relaxed_results

            output = (
                f"No products were found under ${price_limit}.\n\n"
                f"The lowest priced matching product is ${lowest_price}.\n"
                f"Here are the closest available options:\n\n"
            )

            for r in relaxed_results:

                output += (
                    f"Product ID: {r['product_id']}\n"
                    f"Title: {r['title']}\n"
                    f"Vendor: {r['vendor']}\n"
                    f"Price: ${r['price']}\n"
                    f"Available Sizes: {', '.join(r['sizes'])}\n"
                    f"Popularity Score: {r['score']}\n"
                    f"Tags: {r['tags']}\n\n"
                )

            return output

    return (
        "I couldn't find any products matching all those constraints.\n\n"
        "You might try:\n"
        "- Increasing the price range\n"
        "- Removing one style requirement\n"
        "- Trying a different size"
    )

# -------------------------------------------------
# PRODUCT DETAIL TOOL
# -------------------------------------------------

def get_product(product_id: str):
    """
    Retrieve detailed information about a specific product.
    Only product IDs returned from the last search are valid.
    Prevents hallucinated product lookups.
    """

    valid_ids = [p["product_id"] for p in LAST_SEARCH_RESULTS]

    if product_id not in valid_ids:
        return "Invalid product_id. Use only IDs returned by search."

    df = get_products()

    product = df[df["product_id"].astype(str) == str(product_id)]

    if product.empty:
        return "Product not found."

    row = product.iloc[0]

    sizes = _normalize_sizes_field(row["sizes_available"])

    return (
        f"Product Details\n\n"
        f"Title: {row['title']}\n"
        f"Vendor: {row['vendor']}\n"
        f"Price: ${row['price']}\n"
        f"Available Sizes: {', '.join(sizes)}\n"
        f"Tags: {row['tags']}"
    )


# -------------------------------------------------
# ORDER TOOLS
# -------------------------------------------------

def normalize_order_id(order_id: str):

    order_id = str(order_id).strip().upper()

    if not order_id.startswith("O"):
        order_id = "O" + order_id

    return order_id


def get_order(order_id: str):
    """
    Retrieve details about a customer order using the order ID.
    Returns product ID, order date, and price paid.
    """

    order_id = normalize_order_id(order_id)

    df = get_orders()

    order = df[df["order_id"] == order_id]

    if order.empty:
        return "Order not found."

    row = order.iloc[0]

    return (
        f"Order ID: {row['order_id']}\n"
        f"Product ID: {row['product_id']}\n"
        f"Order Date: {row['order_date']}\n"
        f"Price Paid: ${row['price_paid']}"
    )


# -------------------------------------------------
# RETURN POLICY TOOL
# -------------------------------------------------

def evaluate_return(order_id: str):
    """
    Evaluate whether an order is eligible for return
    according to store return policy.

    Considers:
    - sale vs regular items
    - clearance items
    - 30 day return window
    """


    order_id = normalize_order_id(order_id)

    orders = get_orders()
    products = get_products()

    order = orders[orders["order_id"] == order_id]

    if order.empty:
        return "I couldn't find that order. Please check the order ID."

    order = order.iloc[0]

    product = products[
        products["product_id"] == order["product_id"]
    ].iloc[0]

    order_date = datetime.strptime(str(order["order_date"]), "%Y-%m-%d")

    days_since = (datetime.now() - order_date).days

    if product["is_clearance"]:

        return (
            f"You ordered {product['title']} on {order['order_date']}.\n\n"
            "This was a clearance item and clearance products are final sale."
        )

    if product["is_sale"]:

        if days_since <= 30:

            return (
                f"You ordered {product['title']} on {order['order_date']}.\n\n"
                "Sale items qualify for store credit only.\n"
                f"You can receive ${order['price_paid']} in store credit."
            )

        else:

            return (
                f"The order was placed {days_since} days ago.\n"
                "This exceeds the 30 day return window."
            )

    if days_since <= 30:

        return (
            f"You ordered {product['title']} on {order['order_date']}.\n\n"
            "The item qualifies for a full refund."
        )

    return (
        f"The purchase was {days_since} days ago.\n"
        "This is outside the 30 day return window."
    )