"""A language model, whatever the vendor. Services only see this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class Reply:
    text: str = ""
    data: Optional[Any] = None   # parsed JSON when a schema was given
    pending: bool = False        # manual impl: the answer comes later through the inbox
    tokens_in: int = 0
    tokens_out: int = 0
    cache_read: int = 0


class Llm(ABC):
    @abstractmethod
    def describe(self) -> Dict[str, str]:
        """{"impl", "model", "runtime"} for usage records."""

    @abstractmethod
    def complete(self, prompt: str, images: Optional[List[str]] = None,
                 schema: Optional[Dict[str, Any]] = None, system: str = "") -> Reply:
        """Answer the prompt; with a JSON schema, `data` holds the parsed object."""
