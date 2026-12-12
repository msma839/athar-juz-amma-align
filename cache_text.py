import json
import time
import urllib.request

UA = "InstinctResearch/1.0 (contact: msma8399@gmail.com)"
out = {}
for s in range(78, 115):
    url = f"https://api.alquran.cloud/v1/surah/{s}/quran-uthmani"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.load(r)
            out[str(s)] = {str(a["numberInSurah"]): a["text"] for a in d["data"]["ayahs"]}
            print(s, "ok", len(out[str(s)]))
            break
        except Exception as e:
            print(s, "retry", attempt, str(e)[:80])
            time.sleep(3 * (attempt + 1))
    time.sleep(0.7)
json.dump(out, open("/tmp/align-repo/quran_uthmani.json", "w"), ensure_ascii=False)
print("surahs cached:", len(out))
