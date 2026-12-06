"""Consent-witnessed multi-voice persona registry for runtime speaker switching."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


_VOICE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


@dataclass(frozen=True)
class VoiceEntry:
    """One consented reference voice with verified audio and permission digests."""

    voice_id: str
    display_name: str
    reference_path: Path
    sha256: str
    permission_sha256: str
    transcript: str = ""
    accent: str = "British English"
    gender_style: str = "unspecified"
    speaker_embedding: bool = True

    def __post_init__(self):
        if not isinstance(self.voice_id, str) or not _VOICE_ID_RE.fullmatch(self.voice_id):
            raise ValueError(f"Invalid voice_id: {self.voice_id!r}")
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError(f"Voice {self.voice_id!r} requires a non-empty display_name")
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise ValueError(f"Voice {self.voice_id!r} requires a 64-hex audio sha256")
        if not isinstance(self.permission_sha256, str) or not _SHA256_RE.fullmatch(self.permission_sha256):
            raise ValueError(f"Voice {self.voice_id!r} requires a verified permission_sha256")
        path = Path(self.reference_path)
        if not path.is_file():
            raise ValueError(f"Voice {self.voice_id!r} reference audio does not exist: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != self.sha256:
            raise ValueError(f"Voice {self.voice_id!r} reference audio sha256 mismatch")
        if not self.speaker_embedding and not self.transcript.strip():
            raise ValueError(f"Voice {self.voice_id!r} requires a transcript when speaker_embedding=False")

    def identity(self) -> dict:
        return dict(
            sha256=self.sha256,
            transcript=self.transcript,
            permission_sha256=self.permission_sha256,
        )

    def metadata(self) -> dict:
        return dict(
            voice_id=self.voice_id,
            display_name=self.display_name,
            accent=self.accent,
            gender_style=self.gender_style,
            speaker_embedding=self.speaker_embedding,
            sha256=self.sha256,
            permission_sha256=self.permission_sha256,
        )


class VoiceSpeakerRouter:
    """Runtime speaker lookup table keyed by consented voice_id."""

    def __init__(self, speakers: dict, default_voice: str, metadata: dict[str, dict] | None = None):
        if not speakers or default_voice not in speakers:
            raise ValueError("VoiceSpeakerRouter requires a non-empty speaker map and valid default_voice")
        self._speakers = dict(speakers)
        self.default_voice = default_voice
        self._metadata = dict(metadata or {})

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._speakers)

    def metadata(self) -> list[dict]:
        return [self._metadata[name] for name in self._speakers if name in self._metadata]

    def speaker_for(self, voice_id: str):
        if not isinstance(voice_id, str) or voice_id not in self._speakers:
            raise ValueError(f"Unknown voice_id: {voice_id!r}")
        return self._speakers[voice_id]


class VoiceBank:
    """Ordered collection of consented VoiceEntry records."""

    def __init__(self, entries: tuple[VoiceEntry, ...] | list[VoiceEntry], *, default_voice: str | None = None):
        items = tuple(entries)
        if not items:
            raise ValueError("VoiceBank requires at least one consented voice")
        seen = set()
        for entry in items:
            if not isinstance(entry, VoiceEntry):
                raise ValueError("VoiceBank entries must be VoiceEntry instances")
            if entry.voice_id in seen:
                raise ValueError(f"Duplicate voice_id in VoiceBank: {entry.voice_id!r}")
            seen.add(entry.voice_id)
        self.entries = items
        self.by_id = {entry.voice_id: entry for entry in items}
        self.default_voice = default_voice or items[0].voice_id
        if self.default_voice not in self.by_id:
            raise ValueError(f"Default voice {self.default_voice!r} is not in VoiceBank")

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> "VoiceBank":
        path = Path(manifest_path)
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict) or not isinstance(payload.get("voices"), list):
            raise ValueError("VoiceBank manifest must be a JSON object with a 'voices' list")
        base = path.parent
        entries = []
        for item in payload["voices"]:
            ref = Path(item["reference_path"])
            if not ref.is_absolute():
                ref = (base / ref).resolve()
            entries.append(
                VoiceEntry(
                    voice_id=item["voice_id"],
                    display_name=item["display_name"],
                    reference_path=ref,
                    sha256=item["sha256"],
                    permission_sha256=item["permission_sha256"],
                    transcript=item.get("transcript", ""),
                    accent=item.get("accent", "British English"),
                    gender_style=item.get("gender_style", "unspecified"),
                    speaker_embedding=bool(item.get("speaker_embedding", True)),
                )
            )
        return cls(entries, default_voice=payload.get("default_voice"))

    async def materialize(self, endpoint: str, *, session, cached: bool = True) -> VoiceSpeakerRouter:
        from duplex_v2.speech import QwenSpeaker

        speakers = {}
        metadata = {}
        for entry in self.entries:
            if cached:
                speaker = await QwenSpeaker.cached(
                    endpoint,
                    entry.reference_path,
                    entry.identity(),
                    session=session,
                    speaker_embedding=entry.speaker_embedding,
                )
            else:
                speaker = QwenSpeaker(
                    endpoint,
                    entry.reference_path,
                    entry.identity(),
                    session=session,
                    speaker_embedding=entry.speaker_embedding,
                )
            speakers[entry.voice_id] = speaker
            metadata[entry.voice_id] = entry.metadata()
        return VoiceSpeakerRouter(speakers, self.default_voice, metadata)
