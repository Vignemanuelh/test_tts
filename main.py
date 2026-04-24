import os
import time
import base64
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain.messages import HumanMessage
from mistralai.client import Mistral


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
# ai_msg = llm.invoke(messages)
# ai_msg

# print(ai_msg.content)

api_key = os.getenv("MISTRAL_API_KEY")
model = "voxtral-mini-latest"

client = Mistral(api_key=api_key)



# Encode the audio file in base64
with open("WhatsApp Ptt 2026-04-13 at 10.24.52 AM.ogg", "rb") as f:
    content = f.read()
audio_base64 = base64.b64encode(content).decode('utf-8')

chat_response = client.chat.complete(
    model=model,
    messages=[{
        "role": "user",
        "content": [
            {
                "type": "input_audio",
                "input_audio": audio_base64,
            },
            {
                "type": "text",
                "text": "Transcrire ce fichier en texte"
            },
        ]
    }],
)
print("------------------------------------\n")
print(chat_response)   






























