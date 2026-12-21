import json
from services.config.workout_config import PROMPT


class LLMCoach:
    def __init__(self, groq_client, model="qwen/qwen3.8-27b"):
        self.client = groq_client
        self.model = model
        self.history = []
        self.system_prompt = PROMPT

    def give_feedback(self, event, issue=None, summary=None):
        prompt = f"Event: {event}"

        if issue:
            prompt += f" Form Issue: {issue}"

        if summary:
            prompt += f" Summary: {json.dumps(summary)}"

        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.history[-10:],
            {"role": "user", "content": prompt},
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.4,
        )

        text = response.choices[0].message.content.strip()
        self.history.append({"role": "assistant", "content": text})

        return text
