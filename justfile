stt:
  uv run ./stt_from_mic_mlx.py

tts:
  echo "this is a test" | uv run ./tts_mlx.py - - --quantize 8

sttts:
  concurrently \
    "uv run ./stt_from_mic_mlx.py" \
    "uv run ./tts_mlx_streaming.py --quantize 8 --udp-mode -"
