"""Claude through the Anthropic API (needs ANTHROPIC_API_KEY; billed per token, not by Claude Max)."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..interfaces import Llm, Reply


class ClaudeLlm(Llm):
    def __init__(self, model: str, max_tokens: int = 4000) -> None:
        import anthropic  # type: ignore  # installed with the [llm] extra
        self.client = anthropic.Anthropic()
        self.model, self.max_tokens = model, max_tokens

    def describe(self) -> Dict[str, str]:
        return {"impl": "claude", "model": self.model, "runtime": "http_api"}

    def complete(self, prompt: str, images: Optional[List[str]] = None,
                 schema: Optional[Dict[str, Any]] = None, system: str = "") -> Reply:
        content: List[Dict[str, Any]] = []
        for p in images or []:
            mt = mimetypes.guess_type(p)[0] or "image/png"
            data = base64.standard_b64encode(Path(p).read_bytes()).decode()
            content.append({"type": "image", "source": {"type": "base64", "media_type": mt, "data": data}})
        text = prompt
        if schema:
            text += ("\n\nReply with only a JSON object matching this JSON schema:\n"
                     + json.dumps(schema))
        content.append({"type": "text", "text": text})
        kwargs: Dict[str, Any] = {"model": self.model, "max_tokens": self.max_tokens,
                                  "messages": [{"role": "user", "content": content}]}
        if system:
            kwargs["system"] = system
        msg = self.client.messages.create(**kwargs)
        out = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        u = msg.usage
        return Reply(text=out, data=_json(out) if schema else None,
                     tokens_in=getattr(u, "input_tokens", 0) or 0,
                     tokens_out=getattr(u, "output_tokens", 0) or 0,
                     cache_read=getattr(u, "cache_read_input_tokens", 0) or 0)


def _json(text: str) -> Optional[Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
