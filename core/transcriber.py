import whisper 
import os

WHISPER_MODEL = os.getenv("WHISPER_MODEL",'small')

_model = None 

def load_model():
  global _model 
  if _model is None:
    print(f"Loading whisper model:{WHISPER_MODEL}")
    _model = whisper.load_model(WHISPER_MODEL)
    print("whisper model is loaded.")
  
  return _model 

def transcribe_chunk_whisper(chunk_path:str) -> str:
  model = load_model()

  result = model.transcribe(chunk_path,task="transcribe")

  return result['text']

def transcribe_all_audio(chunks:list) -> str:
  full_transcript = ""
  
  for i, chunk in enumerate(chunks): # enumerate converts lists into dictionary
    print(f"Transcribing chunk {i+1}/{len(chunks)}..")
    text = transcribe_chunk_whisper(chunk)
    full_transcript += text + " "

  print("Transcription completed.")

  return full_transcript.strip()