
from google import genai
import os
from src.config import GEMINI_API_KEY, GEMINI_MODEL
from dotenv import load_dotenv
load_dotenv()
client = genai.Client(api_key=GEMINI_API_KEY)
print('Available embedding models:')
for m in client.models.list():
    if 'embed' in m.name.lower():
        print(' ', m.name)
