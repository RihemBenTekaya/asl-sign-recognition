"""Construction de la phrase à partir des signes reconnus (gloses ASL -> texte)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SignEvent:
    gloss: str
    start_s: float
    end_s: float
    confidence: float


@dataclass
class SentenceBuilder:
    display_text: dict[str, str]
    events: list[SignEvent] = field(default_factory=list)

    def add(self, gloss: str, start_s: float, end_s: float, confidence: float) -> None:
        self.events.append(SignEvent(gloss, start_s, end_s, confidence))

    def undo(self) -> None:
        if self.events:
            self.events.pop()

    def clear(self) -> None:
        self.events.clear()

    @property
    def glosses(self) -> list[str]:
        return [e.gloss for e in self.events]

    def gloss_string(self) -> str:
        """Transcription en gloses (convention : majuscules), ex. « ME HELP YOU »."""
        return " ".join(g.upper().replace("_", "-") for g in self.glosses)

    def text(self) -> str:
        """Traduction simple en anglais lisible.

        L'ASL a sa propre grammaire : on ne fait ici qu'une conversion mot à mot
        avec quelques règles (« me » en sujet -> « I », majuscule, ponctuation).
        """
        words = []
        for i, g in enumerate(self.glosses):
            w = self.display_text.get(g, g.replace("_", " "))
            if not w:
                continue
            if g == "me" and i == 0 and len(self.glosses) > 1:
                w = "I"
            words.append(w)
        if not words:
            return ""
        sentence = " ".join(words)
        return sentence[0].upper() + sentence[1:] + "."
