import os
import time
import base64
from dotenv import load_dotenv
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage

# Charger les variables d'environnement
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    print("Erreur: GOOGLE_API_KEY introuvable dans le fichier .env")
    exit(1)

def test_stt(audio_file_path: str):
    """Teste la fonction Speech-To-Text avec Gemini 2.5 Flash"""
    print(f"\n--- Test STT (Transcription) sur {audio_file_path} ---")
    
    if not os.path.exists(audio_file_path):
        print(f"Erreur: Le fichier {audio_file_path} n'existe pas.")
        return

    # Upload du fichier via le client natif google-genai
    print("1. Téléchargement du fichier vers Google...")
    client = genai.Client(api_key=GOOGLE_API_KEY)
    myfile = client.files.upload(file=audio_file_path)
    
    # Attente de la fin du traitement
    print("2. En attente du traitement du fichier...")
    while myfile.state.name == "PROCESSING":
        time.sleep(2)
        myfile = client.files.get(name=myfile.name)
        print("   Toujours en traitement...")
    
    if myfile.state.name == "FAILED":
        print("Erreur lors du traitement du fichier par Google.")
        return
        
    print("3. Fichier prêt ! Analyse par Gemini 2.5 Flash...")
    
    # Appel du modèle natif Google (sans passer par LangChain pour la gestion du fichier)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            myfile,
            "Please transcribe this audio exactly as spoken. If it's in French, transcribe in French. Do not add any extra commentary."
        ]
    )
    
    print("\n--- RÉSULTAT STT ---")
    print(response.text)
    print("--------------------\n")

def test_tts(text_to_speak: str, output_file: str = "output.wav"):
    """Teste la fonction Text-To-Speech avec Gemini 2.5 Flash TTS"""
    print(f"\n--- Test TTS sur le texte : '{text_to_speak}' ---")
    print("1. Génération de l'audio par Gemini 2.5 Flash TTS...")
    
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-preview-tts",
        api_key=GOOGLE_API_KEY,
    )

    response = model.invoke(text_to_speak)
    
    print("2. Sauvegarde du fichier audio...")
    wav_data = response.additional_kwargs.get("audio")
    
    if wav_data:
        # L'audio est généralement renvoyé encodé en base64
        if isinstance(wav_data, str):
            wav_data = base64.b64decode(wav_data)
            
        with open(output_file, "wb") as f:
            f.write(wav_data)
        print(f"Succès ! Audio sauvegardé sous {output_file}")
    else:
        print("Erreur: Aucune donnée audio n'a été retournée par le modèle.")

if __name__ == "__main__":
    # === MENU DE TEST ===
    
    # 1. Test du Text-To-Speech (TTS)
    # Génère un fichier audio à partir de texte
    # texte_test = "Bonjour, bienvenue sur Voxtral. Ceci est un test de notre système vocal."
    # test_tts(texte_test, "test_vocal.wav")
    # 
    # 2. Test du Speech-To-Text (STT)
    # Transcrit le fichier audio généré juste au-dessus. 
    # Décommentez la ligne ci-dessous une fois que le fichier wav a été créé pour tester.
    test_stt("test_vocal.wav")