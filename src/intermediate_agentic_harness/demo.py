import asyncio

from intermediate_agentic_harness import (
    DemoModel,
    Principal,
    create_demo_tools,
    run_agent,
)


async def main() -> None:
    answer = await run_agent(
        "When is version 2.4 planned?",
        model=DemoModel(),
        available_tools=create_demo_tools(),
        principal=Principal("demo-user", frozenset({"notes:read"})),
    )
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
