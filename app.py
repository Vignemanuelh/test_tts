import os
import wave
from piper.voice import PiperVoice

audios_directory = './audios/'
voices_directory = './voices/'

def load_tts(voice_path, config_path):
    return PiperVoice.load(voice_path, config_path, use_cuda=False)
# 
# def load_tts(voice_path):
    # return PiperVoice.load(voice_path, use_cuda=False)

def synthesize_audio(text, output_path):
    piper_voice_path = voices_directory + "fr_FR-upmc-medium.onnx"
    piper_config_path = f"{piper_voice_path}.json"

    # syn_config = SynthesisConfig(
        # volume=0.7,  # half as loud
        # length_scale=1.0,  # twice as slow
        # noise_scale=1.0,  # more audio variation
        # noise_w_scale=1.0,  # more speaking variation
        # normalize_audio=False, # use raw audio from voice
    # )

    tts_model = load_tts(piper_voice_path, piper_config_path)
    with wave.open(output_path, "wb") as wav_file:
        tts_model.synthesize_wav(text, wav_file)

text= """
    Bonjour, Comment allez-vous aujourd'hui?
    Il y a deux niveaux d'exécution. 
    Le premier niveau consiste à mettre en œuvre et ajuster l'API d'un LLM dans un système qui est pour répondre à des questions simples et tout sans aucune modification du modèle. 
    Le second niveau, c'est de fournir une base de connaissances avec un système à l'aigu pour répondre aux préoccupations et tout. 
    Et le troisième niveau, c'est les agents, c'est-à-dire la création d'un workflow, par exemple, pour répondre à des mails, pour faire des recherches sur le web, faire un rapport, même du scanning et traiter des images, en quelque sorte, on envoie une image, il y a le scan et tout ce qui a suivi l'image en fait, donc des trucs comme ça
"""
synthesize_audio(text, audios_directory+"output.wav")
