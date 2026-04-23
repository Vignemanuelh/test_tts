import os
import time
import base64
from dotenv import load_dotenv
from google import genai
from langchain_mistralai import ChatMistralAI
from langchain.messages import HumanMessage

# Charger les variables d'environnement
load_dotenv()
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

if not MISTRAL_API_KEY:
    print("Erreur: MISTRAL_API_KEY introuvable dans le fichier .env")
    exit(1)


llm = ChatMistralAI(
    model="mistral-large-latest",
    temperature=0,
    max_retries=2,
    api_key=MISTRAL_API_KEY,
)

messages = [
    (
        "system",
        "You are a helpful assistant that help to search the bourses to study in french when you are at in the benin ",
    ),
    ("human", "Je cherche une bourse et j'ai la licence en Génie Logiciel"),
]
ai_msg = llm.invoke(messages)
ai_msg

print(ai_msg.content)
































