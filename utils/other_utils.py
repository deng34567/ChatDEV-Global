import ast
import json
import logging
import re
from time import sleep
from typing import Union

# =============================
# Singleton Decorator
# =============================
def Singleton(cls):
    instances = {}

    def get_instance(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]

    return get_instance


# =============================
# JSON Formatter Class
# =============================
class JsonFormat:
    def __init__(self, query_func):
        self.query_func = query_func

    def load_json_with_invalid_escape(self, json_str: str) -> dict:
        """Handle slightly malformed JSON or Python-dict-like strings."""
        json_str = self._escape_control_chars_in_strings(str(json_str or "").strip())

        try:
            return json.loads(json_str)
        except Exception:
            try:
                value = ast.literal_eval(json_str)
                return value if isinstance(value, dict) else {'action': 'Error', 'parameter': 'Invalid JSON format'}
            except Exception:
                return {'action': 'Error', 'parameter': 'Invalid JSON format'}

    def _strip_wrappers(self, text: str) -> str:
        text = str(text or "").strip()
        text = text.replace("```json", "").replace("```", "")
        text = re.sub(r"<think>[\s\S]*?</think>", "", text)
        text = text.replace("<think>", "").replace("</think>", "")
        return text.strip()

    def _escape_control_chars_in_strings(self, text: str) -> str:
        if not text:
            return text

        result = []
        in_string = False
        quote_char = ""
        escape_next = False

        for ch in text:
            if escape_next:
                result.append(ch)
                escape_next = False
                continue

            if ch == "\\":
                result.append(ch)
                escape_next = True
                continue

            if in_string:
                if ch == quote_char:
                    in_string = False
                    quote_char = ""
                    result.append(ch)
                elif ch == "\n":
                    result.append("\\n")
                elif ch == "\r":
                    result.append("\\r")
                elif ch == "\t":
                    result.append("\\t")
                else:
                    result.append(ch)
                continue

            if ch in ('"', "'"):
                in_string = True
                quote_char = ch
            result.append(ch)

        return "".join(result)

    def _extract_json_objects(self, text: str) -> list[str]:
        objects = []
        for start in [index for index, ch in enumerate(text) if ch == "{"]:
            depth = 0
            in_string = False
            quote_char = ""
            escape_next = False

            for index in range(start, len(text)):
                ch = text[index]

                if escape_next:
                    escape_next = False
                    continue

                if ch == "\\":
                    escape_next = True
                    continue

                if in_string:
                    if ch == quote_char:
                        in_string = False
                        quote_char = ""
                    continue

                if ch in ('"', "'"):
                    in_string = True
                    quote_char = ch
                    continue

                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start:index + 1]
                        if "action" in candidate and "parameter" in candidate:
                            objects.append(candidate)
                        break

        return objects

    def _candidate_json_strings(self, text: str) -> list[str]:
        cleaned = self._strip_wrappers(text)
        candidates = []

        if cleaned:
            candidates.append(cleaned.strip())

        for candidate in self._extract_json_objects(cleaned):
            candidates.append(candidate.strip())

        unique_candidates = []
        seen = set()
        for candidate in candidates:
            normalized = candidate.strip().rstrip("。；;.,")
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            unique_candidates.append(normalized)
        return unique_candidates

    def json_check(self, text: str) -> tuple[bool, Union[dict, str]]:
        for candidate in self._candidate_json_strings(text):
            try:
                d = self.load_json_with_invalid_escape(candidate)
            except Exception:
                continue

            if not isinstance(d, dict):
                continue
            if "action" not in d or "parameter" not in d:
                continue

            action = d.get("action")
            if action in (None, "", "Error"):
                continue

            return True, {
                "action": action,
                "parameter": "" if d.get("parameter") is None else d.get("parameter"),
            }
        return False, ""

    def json_reformat(self, text: str, max_try_times: int = 3) -> dict:
        """Reformat GPT text to strict JSON object."""
        prompt_template = """
        Extract exactly one JSON object from the text below.
        Text: {}
        Return only one plain-text JSON object in the format {{"action": "", "parameter": ""}}.
        If the text already contains a valid JSON object with keys "action" and "parameter", return that object unchanged.
        Do not explain, summarize, add markdown, add code fences, or include any text before or after the JSON object.
        If no valid JSON object can be recovered, return {{"action": "Error", "parameter": "Error"}}.
        """
        for _ in range(max_try_times):
            text = self._strip_wrappers(text)
            text = text.replace("null", '"Error"').replace("None", '"Error"')
            valid, json_obj = self.json_check(text)
            if valid:
                return json_obj
            logging.info(f"Error format:\n{text}")
            text, _ = self.query_func(prompt_template.format(text), max_tokens_override=256)
            sleep(1)
        return {'action': 'Error', 'parameter': 'Error'}
