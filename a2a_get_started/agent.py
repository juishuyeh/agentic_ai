# agent.py
import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent  # ← 換這裡
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("LITELLM_MODEL", "local/qwen3.6-35b-a3b"),
    base_url=os.getenv("LITELLM_BASE_URL"),
    api_key=os.getenv("LITELLM_API_KEY"),
)


@tool
def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"Weather in {city}: Sunny, 25°C"


agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="你是一個有用的助手。",
)
# uv run langgraph dev --host 0.0.0.0 --port 2024 --no-browser
