from src.agent import EstateLeadAgent


def main() -> None:
    agent = EstateLeadAgent()
    print("Assistant:", agent.start())
    print("Assistant: What is your name?")
    while True:
        try:
            message = input("Visitor: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("Assistant: Thank you for chatting with us. Goodbye.")
            break
        if not message:
            continue
        print("Assistant:", agent.chat(message))
        if agent.state == "ended":
            break


if __name__ == "__main__":
    main()
