"""Print the model names your Groq key can use, so you can set GROQ_MODEL in .env."""
from src import llm

try:
    for m in llm.list_models():
        print(m)
except llm.LLMError as e:
    print("Could not list models:", e)
