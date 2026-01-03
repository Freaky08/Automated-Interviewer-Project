from openai import OpenAI
from config import OPENAI_API_KEY
from utils.prompt_builder import build_holistic_evaluation_prompt

client = OpenAI(api_key=OPENAI_API_KEY)

class EvaluationAgent:
    def evaluate(
        self,
        ocr_text: str,
        vlm_caption: str,
        explanation_text: str,
        question: str,
        answer_text: str
    ) -> str:
        prompt = build_holistic_evaluation_prompt(
            ocr_text=ocr_text,
            vlm_caption=vlm_caption,
            explanation_text=explanation_text,
            question=question,
            answer_text=answer_text
        )

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )

        return response.choices[0].message.content.strip()
