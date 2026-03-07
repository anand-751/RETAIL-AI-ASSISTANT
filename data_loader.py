import pandas as pd

# Load datasets
products_df = pd.read_csv("product_inventory.csv")
orders_df = pd.read_csv("orders.csv")

# Load policy
with open("policy.txt", "r") as f:
    policy_text = f.read()


def get_products():
    return products_df


def get_orders():
    return orders_df


def get_policy():
    return policy_text