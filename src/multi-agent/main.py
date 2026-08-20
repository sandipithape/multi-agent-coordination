from agents import Agent, Runner, set_default_openai_api, set_default_openai_client, set_tracing_disabled
from dotenv import load_dotenv
import asyncio
from openai import AsyncOpenAI
import os
from pydantic import BaseModel, Field
from typing import Literal, Optional
from models import TranslationResult, MathResult, CoordinatorDecision

load_dotenv()



# ======================
# Main Function
# ======================

async def main():
    set_tracing_disabled(True)
    set_default_openai_api("chat_completions")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file")

    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    set_default_openai_client(client)

    # ======================
    # Specialist Agents
    # ======================

    language_agent = Agent(
        name="Marathi Translator",
        instructions=(
            "You are an expert English to Marathi translator. "
            "Translate the given English text into natural, fluent Marathi. "
            "Do not add any extra commentary."
        ),
        model="gemini-3.5-flash",
        output_type=TranslationResult          # ← Structured Output
    )

    math_agent = Agent(
        name="Math Tutor",
        instructions=(
            "You are an expert math tutor. "
            "Solve the given math problem step-by-step with clear reasoning. "
            "Be precise and educational."
        ),
        model="gemini-3.5-flash",
        output_type=MathResult                 # ← Structured Output
    )

    # ======================
    # Smart Coordinator Agent
    # ======================

    coordinator = Agent(
        name="Smart Coordinator",
        instructions=(
            "You are an intelligent routing agent. "
            "Analyze the user's message and decide the intent:\n\n"
            "- Choose 'translation' if the user wants any text converted to Marathi "
            "(even if they don't say the word 'translate'). "
            "Examples: 'How do you say good morning in Marathi?', "
            "'What is the Marathi word for water?', "
            "'Convert this sentence to Marathi: I love coding'.\n\n"
            "- Choose 'math' if the user is asking any mathematical question, "
            "calculation, equation, or problem "
            "(even if they don't say 'solve'). "
            "Examples: 'What is 25 * 4?', 'Find the square root of 144', "
            "'If x + 5 = 12, what is x?'.\n\n"
            "- Choose 'unknown' only if the query is completely unrelated "
            "(e.g. weather, jokes, general knowledge).\n\n"
            "Be smart and infer the intent from context. "
            "Do not ask the user to clarify unless it is truly ambiguous."
        ),
        model="gemini-3.5-flash",
        output_type=CoordinatorDecision        # ← Structured Output
    )

    print("\nSmart Multi-Agent System Ready!")
    print("You can ask me anything related to Marathi translation or Math.\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            print("Please enter something.\n")
            continue

        try:
            # Step 1: Coordinator decides the intent
            decision_result = await Runner.run(coordinator, input=user_input)
            decision: CoordinatorDecision = decision_result.final_output

            print(f"\n[Coordinator] Intent detected: {decision.intent}")
            print(f"[Coordinator] Reasoning: {decision.reasoning}\n")

            # Step 2: Route to the correct specialist agent
            if decision.intent == "translation":
                result = await Runner.run(language_agent, input=user_input)
                output: TranslationResult = result.final_output

                print("Translation Result:")
                print(f"  Original : {output.original_text}")
                print(f"  Marathi  : {output.translated_text}")
                if output.confidence:
                    print(f"  Confidence: {output.confidence}")

            elif decision.intent == "math":
                result = await Runner.run(math_agent, input=user_input)
                output: MathResult = result.final_output

                print("Math Solution:")
                print(f"  Problem : {output.problem}")
                print("\n  Steps:")
                for i, step in enumerate(output.steps, 1):
                    print(f"    {i}. {step}")
                print(f"\n  Final Answer: {output.final_answer}")
                if output.explanation:
                    print(f"  Explanation : {output.explanation}")

            else:
                print("I can only help with Marathi translations or Math problems.")
                if decision.response:
                    print(f"Coordinator says: {decision.response}")

        except Exception as e:
            print(f"\nError: {e}\n")

        # Continue?
        again = input("\nDo you want to ask another question? (yes/no): ").strip().lower()
        if again in ["no", "n"]:
            print("Goodbye!")
            break
        print()


if __name__ == "__main__":
    asyncio.run(main())