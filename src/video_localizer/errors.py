class VideoLocalizerError(Exception):
    """Base exception for expected pipeline failures."""


class ConfigurationError(VideoLocalizerError):
    """Raised when runtime configuration is missing or invalid."""


class ConsentError(VideoLocalizerError):
    """Raised when voice or face consent metadata does not allow the run."""


class ProviderError(VideoLocalizerError):
    """Raised when an external provider request fails."""


class NarrationTimingError(ProviderError):
    """Raised when one generated voice segment cannot fit its scene naturally."""

    def __init__(
        self,
        *,
        segment_index: int,
        word_count: int,
        duration: float,
        required_tempo: float,
        maximum_tempo: float,
    ) -> None:
        self.segment_index = segment_index
        self.word_count = word_count
        self.duration = duration
        self.required_tempo = required_tempo
        self.maximum_tempo = maximum_tempo
        super().__init__(
            "ElevenLabs scene-timed narration is too long for a natural delivery in "
            f"segment {segment_index + 1}: {word_count} words in {duration:.2f}s requires "
            f"{required_tempo:.3f}x tempo; maximum is {maximum_tempo:.3f}x."
        )


class MediaError(VideoLocalizerError):
    """Raised when local media probing or transcoding fails."""
