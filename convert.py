"""
WhatsApp → ChatML JSONL Converter
==================================
Converts one or more WhatsApp exported chat files into a ChatML-format
JSONL dataset ready for fine-tuning (Qwen, Llama, Mistral, Gemma,
LLaMA-Factory, Unsloth, Axolotl).

Supported WhatsApp timestamp formats
-------------------------------------
  12/05/24, 9:30 PM - Name: text          (12h, no brackets)
  12/05/24, 21:30 - Name: text            (24h, no brackets)
  05/12/2024, 21:30 - Name: text          (4-digit year, no brackets)
  [12/05/24, 9:30:11 PM] Name: text       (brackets, with seconds)
  [12/05/24, 21:30] Name: text            (brackets, no seconds)
  [05/12/2024, 9:30 PM] Name: text        (brackets, 4-digit year)

Usage
------
  python convert.py --input chat1.txt chat2.txt \
                    --name "Ziad" \
                    --output dataset.jsonl \
                    --context 6 \
                    --system "You are Ziad..."
"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Regex patterns – order matters (most specific first)
# ---------------------------------------------------------------------------

# Bracketed:  [DD/MM/YY, HH:MM:SS AM] Name: text
#             [DD/MM/YYYY, HH:MM AM] Name: text
_BRACKET = re.compile(
    r"^\["
    r"(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})"   # date
    r",\s*"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp][Mm])?)"  # time (optional seconds, optional AM/PM)
    r"\]\s*"
    r"([^:]+?)"                                 # sender  (non-greedy, stops at first colon)
    r":\s*(.*)$",                               # text
    re.DOTALL,
)

# Non-bracketed:  DD/MM/YY, HH:MM AM - Name: text
#                 DD/MM/YYYY, HH:MM - Name: text
_NO_BRACKET = re.compile(
    r"^(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})"   # date
    r",\s*"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp][Mm])?)"  # time
    r"\s*-\s*"
    r"([^:]+?)"                                 # sender
    r":\s*(.*)$",
    re.DOTALL,
)

MESSAGE_PATTERNS: List[re.Pattern] = [_BRACKET, _NO_BRACKET]

# ---------------------------------------------------------------------------
# System-level / meta messages to discard
# ---------------------------------------------------------------------------

_SYSTEM_SUBSTRINGS: Tuple[str, ...] = (
    "messages and calls are end-to-end encrypted",
    "<media omitted>",
    "you deleted this message",
    "this message was deleted",
    "missed voice call",
    "missed video call",
    "voice call",
    "video call",
    "added ",
    "removed ",
    "changed the group description",
    "changed the subject",
    "created group",
    "changed the group icon",
    "changed this group's icon",
    "joined using this group's invite link",
    "left",
    "was added",
    "your security code with",
    "tap to learn more",
    "null",
    "\u200e",   # left-to-right mark – sometimes appears as standalone
)

# Stickers / attachments that add nothing
_ATTACHMENT_RE = re.compile(
    r"^\s*(\u200e\s*)?(image|video|audio|document|sticker|gif|contact card) omitted\s*$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Unicode noise
# ---------------------------------------------------------------------------

_UNICODE_NOISE = {
    "\u200e": "",   # left-to-right mark
    "\u200f": "",   # right-to-left mark
    "\u202f": " ",  # narrow no-break space
    "\u00a0": " ",  # non-breaking space
    "\u2060": "",   # word joiner
    "\ufeff": "",   # BOM
}


# ===========================================================================
# Core class
# ===========================================================================

class WhatsAppChatMLConverter:
    """
    Parse ≥1 WhatsApp chat exports and produce a de-duplicated ChatML JSONL
    dataset centred on a single target speaker (the future fine-tuned model).
    """

    def __init__(
        self,
        assistant_name: str,
        output_file: str = "chatml_dataset.jsonl",
        context_window: int = 6,
        min_message_chars: int = 3,
        max_message_chars: int = 2000,
        system_prompt: Optional[str] = None,
    ):
        self.assistant_name_lower = assistant_name.strip().lower()
        self.assistant_name_display = assistant_name.strip()
        self.output_file = output_file
        self.context_window = context_window
        self.min_message_chars = min_message_chars
        self.max_message_chars = max_message_chars
        self.system_prompt = system_prompt

    # ------------------------------------------------------------------
    # Text helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_unicode_noise(text: str) -> str:
        for char, replacement in _UNICODE_NOISE.items():
            text = text.replace(char, replacement)
        return text

    def _clean_text(self, text: str) -> str:
        text = self._strip_unicode_noise(text)
        # Collapse blank lines, strip each line
        lines = [ln.strip() for ln in text.splitlines()]
        lines = [ln for ln in lines if ln]
        text = "\n".join(lines).strip()
        # Collapse runs of 3+ newlines into 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text

    def _is_system_message(self, text: str) -> bool:
        if not text:
            return True
        t = text.lower()
        if _ATTACHMENT_RE.match(text):
            return True
        for sub in _SYSTEM_SUBSTRINGS:
            if sub in t:
                return True
        return False

    def _is_valid_content(self, text: str) -> bool:
        if len(text) < self.min_message_chars:
            return False
        if len(text) > self.max_message_chars:
            # Truncate silently rather than discard entirely
            return True
        return True

    def _truncate_if_needed(self, text: str) -> str:
        if len(text) > self.max_message_chars:
            return text[: self.max_message_chars].rstrip() + " …"
        return text

    def _normalise_sender(self, sender: str) -> str:
        """Strip WhatsApp formatting artefacts from sender names."""
        sender = self._strip_unicode_noise(sender).strip()
        # Remove leading ~  (sometimes present in group exports)
        sender = sender.lstrip("~").strip()
        return sender

    def _is_assistant(self, sender: str) -> bool:
        return sender.lower() == self.assistant_name_lower

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    def _try_parse_line(self, line: str) -> Optional[Dict]:
        """Return {sender, text} if line matches any timestamp pattern."""
        for pattern in MESSAGE_PATTERNS:
            m = pattern.match(line)
            if m:
                # groups: date, time, sender, text
                sender = self._normalise_sender(m.group(3))
                text = m.group(4).strip()
                return {"sender": sender, "text": text}
        return None

    def parse_file(self, filepath: str) -> List[Dict]:
        """Parse a single WhatsApp export file into a list of messages."""
        messages: List[Dict] = []
        current: Optional[Dict] = None

        path = Path(filepath)
        # Try UTF-8 first, fall back to UTF-8-sig (with BOM), then latin-1
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                raw = path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(f"Cannot decode {filepath} with any supported encoding.")

        for line in raw.splitlines():
            line = line.rstrip("\r")
            parsed = self._try_parse_line(line)
            if parsed:
                current = parsed
                messages.append(current)
            else:
                # Continuation line (multi-line message)
                if current is not None:
                    current["text"] += "\n" + line
        return messages

    # ------------------------------------------------------------------
    # Cleaning & merging
    # ------------------------------------------------------------------

    def clean_and_merge(self, messages: List[Dict]) -> List[Dict]:
        """
        1. Clean text.
        2. Drop system / meta messages.
        3. Merge consecutive messages from the same sender.
        """
        cleaned: List[Dict] = []

        for msg in messages:
            text = self._clean_text(msg["text"])
            if self._is_system_message(text):
                continue
            if not self._is_valid_content(text):
                continue
            text = self._truncate_if_needed(text)
            sender = msg["sender"]

            if cleaned and cleaned[-1]["sender"].lower() == sender.lower():
                # Merge with previous
                cleaned[-1]["text"] += "\n" + text
                cleaned[-1]["text"] = self._clean_text(cleaned[-1]["text"])
            else:
                cleaned.append({"sender": sender, "text": text})

        return cleaned

    # ------------------------------------------------------------------
    # Dataset construction  (non-overlapping + no consecutive duplicates)
    # ------------------------------------------------------------------

    def build_dataset(self, messages: List[Dict]) -> List[Dict]:
        """
        Build ChatML samples.

        Strategy
        --------
        * Walk through messages linearly.
        * Every time the assistant sends a message, emit one training sample:
            - context  = up to `context_window` preceding turns
            - response = the assistant's current message
        * The context window always ends at (i-1) so samples are naturally
          non-overlapping in their *response* position.
        * A sample is skipped if:
            - context is empty (assistant opened the conversation)
            - the last context turn is already from the assistant (no clear prompt)
        """
        dataset: List[Dict] = []

        for i, msg in enumerate(messages):
            if not self._is_assistant(msg["sender"]):
                continue

            # Build context window
            start = max(0, i - self.context_window)
            context_msgs = messages[start:i]

            if not context_msgs:
                continue

            # The turn immediately before must be from the other party,
            # otherwise the model is "talking to itself" with no clear trigger.
            if self._is_assistant(context_msgs[-1]["sender"]):
                continue

            conversation: List[Dict] = []

            # Optional system prompt
            if self.system_prompt:
                conversation.append(
                    {"role": "system", "content": self.system_prompt}
                )

            for ctx_msg in context_msgs:
                role = "assistant" if self._is_assistant(ctx_msg["sender"]) else "user"
                conversation.append({"role": role, "content": ctx_msg["text"]})

            conversation.append({"role": "assistant", "content": msg["text"]})

            dataset.append({"messages": conversation})

        return dataset

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    @staticmethod
    def _sample_fingerprint(sample: Dict) -> str:
        """SHA-256 of the final assistant response (case-folded, whitespace-normalised)."""
        response = sample["messages"][-1]["content"]
        normalised = re.sub(r"\s+", " ", response.strip().lower())
        return hashlib.sha256(normalised.encode()).hexdigest()

    def deduplicate(self, dataset: List[Dict]) -> List[Dict]:
        seen: set = set()
        unique: List[Dict] = []
        for sample in dataset:
            fp = self._sample_fingerprint(sample)
            if fp not in seen:
                seen.add(fp)
                unique.append(sample)
        return unique

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save_jsonl(self, dataset: List[Dict]) -> None:
        with open(self.output_file, "w", encoding="utf-8") as f:
            for sample in dataset:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # Multi-file entry point
    # ------------------------------------------------------------------

    def run(self, input_files: List[str]) -> None:
        all_messages: List[Dict] = []
        all_samples: List[Dict] = []

        print("=" * 60)
        print(f"  Target speaker  : {self.assistant_name_display}")
        print(f"  Context window  : {self.context_window} turns")
        print(f"  Input files     : {len(input_files)}")
        print("=" * 60)

        for filepath in input_files:
            print(f"\n[FILE] {filepath}")
            raw = self.parse_file(filepath)
            print(f"  Raw lines parsed    : {len(raw)}")

            clean = self.clean_and_merge(raw)
            print(f"  After cleaning      : {len(clean)}")

            assistant_msgs = sum(1 for m in clean if self._is_assistant(m["sender"]))
            print(f"  Assistant messages  : {assistant_msgs}")

            samples = self.build_dataset(clean)
            print(f"  Training samples    : {len(samples)}")

            all_messages.extend(clean)
            all_samples.extend(samples)

        # Global deduplication across all files
        before_dedup = len(all_samples)
        all_samples = self.deduplicate(all_samples)
        removed = before_dedup - len(all_samples)

        print("\n" + "=" * 60)
        print("  SUMMARY")
        print("=" * 60)
        print(f"  Total samples before dedup : {before_dedup}")
        print(f"  Duplicates removed         : {removed}")
        print(f"  Final training samples     : {len(all_samples)}")

        self.save_jsonl(all_samples)
        print(f"  Output file                : {self.output_file}")
        print("=" * 60)


# ===========================================================================
# CLI
# ===========================================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert WhatsApp chat export(s) to ChatML JSONL for fine-tuning.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--input", "-i",
        nargs="+",
        required=True,
        metavar="FILE",
        help="One or more WhatsApp export .txt files.",
    )
    p.add_argument(
        "--name", "-n",
        required=True,
        metavar="NAME",
        help="Exact name of the target speaker (case-insensitive match).",
    )
    p.add_argument(
        "--output", "-o",
        default="chatml_dataset.jsonl",
        metavar="FILE",
        help="Output JSONL file path. (default: chatml_dataset.jsonl)",
    )
    p.add_argument(
        "--context", "-c",
        type=int,
        default=6,
        metavar="N",
        help="Number of preceding turns to include as context. (default: 6)",
    )
    p.add_argument(
        "--min-chars",
        type=int,
        default=3,
        metavar="N",
        help="Minimum character count to keep a message. (default: 3)",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=2000,
        metavar="N",
        help="Maximum character count before truncation. (default: 2000)",
    )
    p.add_argument(
        "--system",
        default=None,
        metavar="PROMPT",
        help=(
            'System prompt to prepend to every sample. '
            'E.g. "You are Ziad, a software engineer from Cairo."'
        ),
    )
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()

    converter = WhatsAppChatMLConverter(
        assistant_name=args.name,
        output_file=args.output,
        context_window=args.context,
        min_message_chars=args.min_chars,
        max_message_chars=args.max_chars,
        system_prompt=args.system,
    )

    converter.run(args.input)