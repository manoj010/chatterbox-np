Reference voices to clone, as `<name>.wav`: clean, mono, 5-10 s, no music or background noise.
The speech server uses them by name, e.g. `"voice": "saigrace"`. `GET /v1/audio/voices` lists them.

| Voice | Length | Notes |
|---|---|---|
| `achyut_ref_10s` | 10.0 s, 16 kHz | Achyut Ghimire, from the original Nepali fork |
| `saigrace` | 10.0 s, 24 kHz | trimmed to 10 s and normalized to about -1 dBFS |
| `hanma` | 12.8 s, 24 kHz | |
| `female_voice` | 16.6 s, 24 kHz | |

To add a voice, drop a WAV here; no restart is needed. WAVs are gitignored by default, so add new ones with `git add -f`.
