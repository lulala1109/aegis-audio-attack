from .speech_encoder import WhisperAudioEncoder


def build_speech_encoder(config):
    """Build the whisper speech encoder without the official ``.pt`` file.

    The original builder calls ``whisper.load_model(config.speech_encoder)``,
    which requires the openai-whisper package and a local large-v3.pt.  The
    architecture is fixed for large-v3, so it is constructed directly; weights
    are loaded from the model safetensors afterwards.
    """
    speech_encoder_type = getattr(config, "speech_encoder_type", None)
    if "whisper" in str(speech_encoder_type).lower():
        return WhisperAudioEncoder()
    raise ValueError(f"Unknown speech encoder: {speech_encoder_type}")
