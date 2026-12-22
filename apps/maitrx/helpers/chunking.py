import re


class ChunkingService:

    DEFAULT_MAX_CHARS = 280

    @classmethod
    def split_text(
        cls,
        text: str,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> list[str]:
        text = text.strip()

        if not text:
            return []

        sentences = re.split(
            r"(?<=[.!?…])\s+",
            text,
        )

        chunks = []
        current = ""

        for sentence in sentences:
            sentence = sentence.strip()

            if not sentence:
                continue

            if len(sentence) > max_chars:
                if current:
                    chunks.append(current.strip())
                    current = ""

                chunks.extend(
                    cls.split_long_sentence(
                        sentence=sentence,
                        max_chars=max_chars,
                    )
                )

                continue

            candidate = (
                f"{current} {sentence}"
                if current
                else sentence
            )

            if len(candidate) <= max_chars:
                current = candidate
            else:
                chunks.append(current.strip())
                current = sentence

        if current:
            chunks.append(current.strip())

        return chunks

    @staticmethod
    def split_long_sentence(
        sentence: str,
        max_chars: int,
    ) -> list[str]:
        parts = re.split(
            r"(?<=[,;:])\s+",
            sentence,
        )

        chunks = []
        current = ""

        for part in parts:
            part = part.strip()

            if not part:
                continue

            candidate = (
                f"{current} {part}"
                if current
                else part
            )

            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())

                current = part

        if current:
            chunks.append(current.strip())

        return chunks