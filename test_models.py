import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY')

if not GEMINI_API_KEY:
    print("No API key found")
else:
    genai.configure(api_key=GEMINI_API_KEY)
    models_to_test = ['gemini-1.5-flash', 'gemini-1.5-pro', 'gemini-2.0-flash', 'gemini-pro']
    for m_name in models_to_test:
        try:
            print(f"Testing {m_name}...")
            model = genai.GenerativeModel(m_name)
            response = model.generate_content("hi", generation_config={"max_output_tokens": 10})
            print(f"  Success! Response: {response.text}")
            break
        except Exception as e:
            print(f"  Failed {m_name}: {e}")
