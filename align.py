#!/usr/bin/env python3
"""Ayah-level timings: silero VAD -> Tarteel Whisper -> segment-to-ayah matching.

Usage: python align3.py <audio> <surah_number> <out.json>
"""
import json
import re
import sys
import urllib.request

import librosa
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

MODEL = "tarteel-ai/whisper-base-ar-quran"
DIA = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u08D3-\u08FF\u0640]")


def norm(t):
    t = DIA.sub("", t)
    t = re.sub(r"[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي").replace("ة", "ه")
    return re.sub(r"[^\u0621-\u064A]", "", t)


import os as _os
CACHE_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "quran_uthmani.json")


def fetch_ayahs(surah):
    import os
    if os.path.exists(CACHE_PATH):
        cached = json.load(open(CACHE_PATH))
        entry = cached.get(str(surah))
        if entry:
            return [(int(k), v) for k, v in sorted(entry.items(), key=lambda kv: int(kv[0]))]
    url = f"https://api.alquran.cloud/v1/surah/{surah}/quran-uthmani"
    with urllib.request.urlopen(url, timeout=60) as r:
        d = json.load(r)
    return [(a["numberInSurah"], a["text"]) for a in d["data"]["ayahs"]]


def vad(y, sr=16000):
    model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
    get_speech = utils[0]
    ts = get_speech(torch.from_numpy(y), model, sampling_rate=sr,
                    min_speech_duration_ms=400, min_silence_duration_ms=300,
                    speech_pad_ms=80, return_seconds=True)
    out = []
    for it in ts:
        out.append((float(it["start"]), float(it["end"])) if isinstance(it, dict)
                   else (float(it[0]), float(it[1])))
    return out


def main():
    audio, surah, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    y, sr = librosa.load(audio, sr=16000, mono=True)
    duration = len(y) / sr

    model = WhisperForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
    proc = WhisperProcessor.from_pretrained(MODEL)
    gc = model.generation_config
    gc.forced_decoder_ids = proc.get_decoder_prompt_ids(language="ar", task="transcribe")
    if hasattr(gc, "language"):
        gc.language = "ar"
    if hasattr(gc, "task"):
        gc.task = "transcribe"

    segs = vad(y)
    seg_texts = []
    for (a, b) in segs:
        clip = y[int(a * sr):int(b * sr)]
        if len(clip) < int(0.3 * sr):
            seg_texts.append((a, b, ""))
            continue
        feats = proc(audio=clip, sampling_rate=sr, return_tensors="pt")["input_features"]
        with torch.no_grad():
            ids = model.generate(feats, generation_config=gc, max_new_tokens=200,
                                 do_sample=False, num_beams=1)
        seg_texts.append((a, b, proc.batch_decode(ids, skip_special_tokens=True)[0].strip()))

    ayahs = fetch_ayahs(surah)
    # flattened reference words with ayah numbers
    ref = []
    for num, text in ayahs:
        for w in text.split():
            nw = norm(w)
            if nw:
                ref.append((nw, num))

    # greedy monotonic consumption: each segment consumes the next ref words it matches
    ptr = 0
    starts = {}
    seen_ayah = False
    for (a, b, text) in seg_texts:
        toks = [norm(t) for t in text.split() if norm(t)]
        if not toks or ptr >= len(ref):
            continue
        joined = "".join(toks)
        if not seen_ayah and len(toks) <= 6 and joined.startswith("بسمالله"):
            continue  # opening basmala, not an ayah

        # local alignment of toks against ref[ptr:ptr+len(toks)*2+6]
        window = ref[ptr: min(len(ref), ptr + len(toks) * 2 + 8)]
        n, m = len(window), len(toks)
        INF = 1e9
        dp = np.full((n + 1, m + 1), INF)
        bt = np.zeros((n + 1, m + 1), dtype=np.int8)
        dp[0, 0] = 0
        for i in range(n + 1):
            for j in range(m + 1):
                if i == 0 and j == 0:
                    continue
                best, arg = INF, -1
                if i > 0 and dp[i - 1, j] + 1.0 < best:
                    best, arg = dp[i - 1, j] + 1.0, 0
                if j > 0 and dp[i, j - 1] + 2.0 < best:
                    best, arg = dp[i, j - 1] + 2.0, 1
                if i > 0 and j > 0:
                    c = 0.0 if window[i - 1][0] == toks[j - 1] else 2.2
                    if dp[i - 1, j - 1] + c < best:
                        best, arg = dp[i - 1, j - 1] + c, 2
                dp[i, j], bt[i, j] = best, arg
        # backtrack: collect matched pairs (ref_offset, tok_index)
        pairs = []
        i, j = n, m
        while i > 0 or j > 0:
            step = bt[i, j]
            if step == 2:
                pairs.append((i - 1, j - 1))
                i, j = i - 1, j - 1
            elif step == 0:
                i -= 1
            else:
                j -= 1
        pairs.reverse()
        matched = [(p, t) for p, t in pairs if window[p][0] == toks[t]]
        if not matched:
            continue
        first_p = min(p for p, _ in matched)
        if first_p > ptr + 5:
            continue
        last_ref = matched[-1][0]
        for (p, t) in matched:
            num = window[p][1]
            if num in starts:
                continue
            frac = t / max(1, m)
            starts[num] = a + frac * (b - a)
            seen_ayah = True
        ptr += last_ref + 1

    known = sorted(starts)
    for num, _ in ayahs:
        if num not in starts:
            before = [x for x in known if x < num]
            after = [x for x in known if x > num]
            lo = starts[before[-1]] if before else 0.0
            hi = starts[after[0]] if after else duration
            starts[num] = lo + (hi - lo) / 2 if hi > lo else lo
    ayah_list = []
    for idx, (num, _) in enumerate(ayahs):
        end = starts[ayahs[idx + 1][0]] if idx + 1 < len(ayahs) else duration
        ayah_list.append({"ayah": num, "start": round(starts[num], 2), "end": round(end, 2)})

    result = {
        "surah": surah, "audio": audio, "duration": round(duration, 2),
        "ayah_count": len(ayahs), "vad_segments": len(segs),
        "matched_ayahs": len(known),
        "transcript": " ".join(t[2] for t in seg_texts)[:600],
        "ayahs": ayah_list,
    }
    json.dump(result, open(out_path, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: result[k] for k in ("surah", "duration", "ayah_count",
                                             "vad_segments", "matched_ayahs")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
