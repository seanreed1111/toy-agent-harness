import argparse

from toy_agentic_harness.demo_model import DemoModel
from toy_agentic_harness.harness import run_agent
from toy_agentic_harness.tools import create_demo_tools


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask the toy agent a question about its notes."
    )
    parser.add_argument("request", help="The question to ask the toy agent.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5,
        help="Maximum model/tool turns (default: 5).",
    )
    args = parser.parse_args()

    answer = run_agent(
        args.request,
        model=DemoModel(),
        available_tools=create_demo_tools(),
        max_steps=args.max_steps,
    )
    print(answer)


if __name__ == "__main__":
    main()
