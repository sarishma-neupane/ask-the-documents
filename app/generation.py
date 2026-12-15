"""Answer the question with the LLM, using only the retrieved passages."""

from __future__ import annotations

import json
import re

from openai import OpenAI

from app import config
from app.retrieval import Hit

HEBREW_LETTER = re.compile(r"[֐-׿]")

NOT_FOUND = {
    "en": "Sorry, I could not find the answer to that in our help-centre documents.",
    "he": "מצטערים, לא מצאתי תשובה לשאלה הזו במסמכי מרכז העזרה שלנו.",
}

SYSTEM_PROMPT = """You are the customer-support assistant of Tavor Trail Gear, an outdoor equipment store.
You answer shoppers' questions using ONLY the numbered passages you are given.
Passages may be in English or Hebrew, whatever the language of the question.

Rules:
- Use only facts stated in the passages. Never use outside knowledge and never guess.
- If the passages do not contain the answer, set "answerable" to false. A passage
  about a related topic (for example the same product, but not its price) is NOT an answer.
- If only part of the question is answered, answer that part and say what is missing.
- Keep the answer short: one to three sentences, with the exact numbers, prices and times.
- Write the answer in {language}, even when the passages are in another language.
- List in "sources" the numbers of the passages that contain the facts you used, most important first.

Reply with a JSON object only:
{{"answerable": true or false, "answer": "...", "sources": [passage numbers]}}"""


def detect_language(text: str) -> str:
    if HEBREW_LETTER.search(text):
        return "he"
    return "en"


def format_passages(hits: list[Hit]) -> str:
    passages = []
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        passages.append(
            f"[{number}] (document: {chunk.document}; section: {chunk.heading})\n{chunk.text}"
        )
    return "\n\n".join(passages)


class Generator:
    def __init__(self) -> None:
        if not config.LLM_API_KEY:
            raise RuntimeError(f"Set {config.LLM_KEY_ENV} (see .env.example).")
        self.client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)

    def answer(self, question: str, hits: list[Hit]) -> dict:
        language = detect_language(question)
        language_name = "Hebrew" if language == "he" else "English"

        response = self.client.chat.completions.create(
            model=config.LLM_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT.format(language=language_name)},
                {
                    "role": "user",
                    "content": f"Passages:\n\n{format_passages(hits)}\n\nQuestion: {question}",
                },
            ],
        )
        reply = read_json(response.choices[0].message.content or "")

        # If the LLM says it can't answer, we don't use its text at all.
        # We send our own fixed message instead, so a guess never reaches the user.
        if not reply.get("answerable"):
            return {"answer": NOT_FOUND[language], "answerable": False, "sources": []}

        answer = str(reply.get("answer") or "").strip()

        used = cited_passages(reply.get("sources"), len(hits))
        if not used:
            # The LLM answered but didn't tell us which passages it used.
            # In that case we just return the top search results as sources.
            used = list(range(len(hits)))

        sources = []
        for index in used[: config.MAX_SOURCES]:
            chunk = hits[index].chunk
            sources.append({"document": chunk.document, "passage": chunk.text})

        return {"answer": answer, "answerable": True, "sources": sources}


def read_json(text: str) -> dict:
    # Turns the LLM reply into a dict. If we can't read it, we return an
    # empty dict, and the caller treats that as "not answerable".
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Sometimes the LLM adds extra text around the JSON,
    # so we try again with only the part between { and }.
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {}


def cited_passages(numbers, passage_count: int) -> list[int]:
    # The LLM numbers passages from 1, but Python lists start at 0, so we subtract 1.
    # We also skip numbers that don't exist and any repeats.
    if not isinstance(numbers, list):
        return []

    positions: list[int] = []
    for number in numbers:
        try:
            position = int(number) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= position < passage_count and position not in positions:
            positions.append(position)
    return positions
