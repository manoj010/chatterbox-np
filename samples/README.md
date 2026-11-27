# Samples

Example outputs of the Nepali fine-tune (`t3_mtl_nepali_final.safetensors`). Every file carries the PerTh watermark.

| File | Text | Voice |
|---|---|---|
| `rainbow_paragraph_achyut.wav` | इन्द्रेणी वा इन्द्रधनुष प्रकाश र रंगबाट उत्पन्न भएको यस्तो घटना हो… (long paragraph) | cloned from `voices/achyut_ref_10s.wav` |
| `greeting_default_voice.wav` | नमस्ते, म तपाईंलाई कसरी सहयोग गर्न सक्छु? | built-in default |
| `short_namaste.wav` | नमस्ते। | built-in default |
| `short_thik_chha.wav` | ठीक छ। | built-in default |

The short clips show the short-sentence fix: before it, one- and two-word inputs ran on for 3–7 s of babble.

Reference clips for cloning live in [`../voices/`](../voices/). Training writes per-epoch samples to `samples/training/`, which is gitignored.
