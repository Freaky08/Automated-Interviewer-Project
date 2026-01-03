def build_question_prompt(ocr_text, caption, speech):
    return f"""
You are an AI technical interviewer.

Project understanding:
• Screen text (slides / code):
{ocr_text}

• Visual understanding (diagrams / UI):
{caption}

• Student explanation (speech):
{speech}

Ask ONE deep technical question that tests:
- Architecture decisions
- Trade-offs
- Implementation understanding
"""

def build_holistic_evaluation_prompt(
    ocr_text: str,
    vlm_caption: str,
    explanation_text: str,
    question: str,
    answer_text: str
) -> str:
    return f"""
You are an experienced technical interviewer.

You must evaluate the student HOLISTICALLY based on:
1. The project that was presented
2. The student's explanation of the project
3. The interview question that was asked
4. The student's spoken answer

-----------------------
PROJECT CONTENT (OCR):
{ocr_text}

VISUAL / DIAGRAM UNDERSTANDING (VLM):
{vlm_caption}

STUDENT PROJECT EXPLANATION (Speech-to-Text):
{explanation_text}

INTERVIEW QUESTION:
{question}

STUDENT ANSWER (Speech-to-Text):
{answer_text}
-----------------------

Now provide a FINAL EVALUATION.

Give scores from 1–10 for:
- Technical Depth
- Clarity of Explanation
- Originality of Approach
- Understanding of Implementation

Then provide:
- Overall Feedback (strengths, weaknesses)
- Specific Improvement Suggestions

IMPORTANT:
• Judge the student’s OVERALL understanding of the project
• Do NOT evaluate only the answer
• Consider consistency between explanation and answer
• Be fair and realistic, like a real interviewer
"""
