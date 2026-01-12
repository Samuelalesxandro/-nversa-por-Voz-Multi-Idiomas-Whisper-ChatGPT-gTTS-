
import os
import argparse
from openai import OpenAI
from gtts import gTTS

def transcrever_audio(client, audio_path, model_stt):
    # Transcrição de áudio (Speech-to-Text)
    # Exemplo oficial usa: client.audio.transcriptions.create(model="gpt-4o-transcribe", file=audio_file) [1](https://platform.openai.com/docs/guides/speech-to-text)
    with open(audio_path, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model=model_stt,
            file=audio_file
        )
    # A resposta vem com o texto em transcription.text [1](https://platform.openai.com/docs/guides/speech-to-text)
    return transcription.text

def responder_chatgpt(client, prompt, model_chat):
    # Chat Completions: gera resposta a partir de mensagens [2](https://platform.openai.com/docs/api-reference/chat)
    response = client.chat.completions.create(
        model=model_chat,
        messages=[
            {"role": "system", "content": "Você é um assistente útil e didático. Responda de forma clara e objetiva."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content

def sintetizar_voz(texto, lang, output_mp3):
    # gTTS converte texto em fala e salva em mp3 usando save() [3](https://gtts.readthedocs.io/en/latest/index.html)
    tts = gTTS(text=texto, lang=lang, slow=False)
    tts.save(output_mp3)

def main():
    parser = argparse.ArgumentParser(description="Conversa por voz: Whisper/OpenAI STT + ChatGPT + gTTS")
    parser.add_argument("--audio", required=True, help="Caminho do arquivo de áudio (wav/mp3/m4a/webm etc.)")
    parser.add_argument("--stt-model", default="whisper-1", help="Modelo de transcrição (ex.: whisper-1, gpt-4o-mini-transcribe, gpt-4o-transcribe)")
    parser.add_argument("--chat-model", default="gpt-4o-mini", help="Modelo do chat (ex.: gpt-4o-mini, gpt-4o)")
    parser.add_argument("--lang", default="pt", help="Idioma do TTS do gTTS (pt, en, es...). Default=pt")
    parser.add_argument("--out", default="resposta.mp3", help="Nome do arquivo mp3 de saída. Default=resposta.mp3")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Defina a variável de ambiente OPENAI_API_KEY antes de executar.")

    client = OpenAI(api_key=api_key)

    # 1) STT
    print("🔊 Transcrevendo áudio...")
    texto_pergunta = transcrever_audio(client, args.audio, args.stt_model)
    print("\n📝 Transcrição:")
    print(texto_pergunta)

    # 2) ChatGPT
    print("\n🤖 Gerando resposta...")
    resposta = responder_chatgpt(client, texto_pergunta, args.chat_model)
    print("\n✅ Resposta (texto):")
    print(resposta)

    # 3) TTS
    print("\n🗣️ Gerando áudio (TTS)...")
    sintetizar_voz(resposta, args.lang, args.out)
    print(f"\n🎧 Áudio salvo em: {args.out}")

if __name__ == "__main__":
    main()
