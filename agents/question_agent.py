from openai import OpenAI
from config import OPENAI_API_KEY
from utils.prompt_builder import build_question_prompt

client = OpenAI(api_key=OPENAI_API_KEY)

class QuestionAgent:
    def generate(self, ocr_text, caption, speech):
        prompt = build_question_prompt(ocr_text, caption, speech)

        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6
        )
        return response.choices[0].message.content
