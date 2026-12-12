# athar-juz-amma-align

Ayah-level timings for Juz' Amma (surahs 78-114) on the CC0 recitations of
Aaqib Azeez (Wikimedia Commons), for the أثر Quran live stream.

Pipeline (our own code, no third-party app code):
1. silero VAD splits the recitation into speech segments.
2. `tarteel-ai/whisper-base-ar-quran` (Apache-2.0) transcribes each segment.
3. A monotonic text alignment maps segments to the Uthmani ayah text
   (api.alquran.cloud) and yields ayah start/end times.

`plan.json` pins the exact Commons file used per surah (CC0 only).

Output: `timings-<surah>.json` per surah, uploaded as a workflow artifact.
