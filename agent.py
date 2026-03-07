from router_agent import route_query
from shopper_agent import shopper_executor
from support_agent import support_executor

def get_user_input():

    print("User: ", end="", flush=True)

    lines = []

    while True:
        line = input()

        # empty line means user finished typing
        if line == "":
            break

        lines.append(line)

    return " ".join(lines)


def main():

    print("\n🛍 Retail AI Assistant Ready\n")

    while True:

        user_input = input("User: ").strip()

        # Exit condition
        if user_input.lower() in ["exit", "quit", "q"]:
            print("\nAssistant: Goodbye! 👋")
            break

        if not user_input:
            continue

        # -------------------------------------------------
        # ROUTE QUERY
        # -------------------------------------------------

        route = route_query(user_input).upper().strip()

        try:

            # -------------------------------------------------
            # SHOPPING ROUTE
            # -------------------------------------------------

            if route == "SHOPPING":

                result = shopper_executor.invoke({
                    "input": user_input
                })

                output = result.get("output", "")

                # If tool returned products but agent didn't explain
                if "Product ID:" in output:

                    explanation_prompt = f"""
                A customer asked: "{user_input}"

                The product search returned:

                {output}

                Recommend ONE product and explain briefly why it matches the request.
                Mention price, available sizes, and popularity score.
                """

                    explanation = shopper_executor.agent.llm.invoke(explanation_prompt)

                    print("\nAssistant:\n", explanation.content)

                else:
                    print("\nAssistant:\n", output)

            # -------------------------------------------------
            # SUPPORT ROUTE
            # -------------------------------------------------

            elif route == "SUPPORT":

                result = support_executor.invoke({
                    "input": user_input
                })

                print("\nAssistant:\n", result["output"], "\n")
                
                
            elif route == "GENERAL":

                print(
                    "\nAssistant:\n"
                    "Hi! 👋 I can help with:\n"
                    "• Product recommendations\n"
                    "• Order returns or refunds\n"
                )

            # -------------------------------------------------
            # FALLBACK (should rarely happen)
            # -------------------------------------------------

            else:

                print(
                    "\nAssistant:\n"
                    "Hi! 👋 I can help with:\n"
                    "• Product recommendations\n"
                    "• Order returns or refunds\n"
                )

        except Exception as e:

            print("\nAssistant: Something went wrong while processing your request.")
            print("Error:", str(e))


# -------------------------------------------------
# ENTRYPOINT
# -------------------------------------------------

if __name__ == "__main__":
    main()