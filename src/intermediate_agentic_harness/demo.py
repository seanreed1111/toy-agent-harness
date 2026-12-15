from intermediate_agentic_harness import DemoModel, create_demo_tools, run_agent


def main() -> None:
    answer = run_agent(
        "When is version 2.4 planned?",
        model=DemoModel(),
        available_tools=create_demo_tools(),
    )
    print(answer)


if __name__ == "__main__":
    main()
