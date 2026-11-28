"""从 Wikidata SPARQL 拉取事实，输出规范化的 facts.jsonl（见 TP_DATA_SPEC.md）。"""
import json, hashlib, time, urllib.parse, urllib.request
from pathlib import Path

OUT = Path("/home/antionair/pkm_experiment/data/facts")
SPARQL = "https://query.wikidata.org/sparql"
UA = {"User-Agent": "tokenport/0.1 (research; contact: local)", "Accept": "application/sparql-results+json"}

# 属性白名单：pid -> (name, attr_id)
ATTRS = {
    "P36":  ("capital", 36),
    "P1082": ("population", 1082),
    "P2046": ("area", 2046),
    "P571": ("inception", 571),
    "P17":  ("country", 17),
    "P159": ("headquarters", 159),
}
CLASSES = {"Q6256": "country", "Q515": "city"}

def sparql(q, retries=3):
    for i in range(retries):
        try:
            url = SPARQL + "?query=" + urllib.parse.quote(q)
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            if i == retries - 1:
                raise
            time.sleep(3)

def q_template(pid, cls, limit):
    return f"""
SELECT ?item ?itemLabel ?value ?valueLabel ?unit WHERE {{
  ?item wdt:P31 wd:{cls} .
  ?item wdt:{pid} ?value .
  OPTIONAL {{ ?value p:{pid}/psv:{pid}/wikibase:quantityUnit ?unit . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
LIMIT {limit}
"""

def normalize_number(raw_text):
    try:
        v = float(raw_text)
    except Exception:
        return None
    if v == int(v):
        return str(int(v))
    return f"{v:.6g}"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    facts, seen = [], set()
    conflicts = []
    for cls, cls_name in CLASSES.items():
        for pid, (name, aid) in ATTRS.items():
            try:
                res = sparql(q_template(pid, cls, 5000))
            except Exception as e:
                print("fail", cls, pid, e, flush=True); continue
            rows = res["results"]["bindings"]
            print(f"{cls_name} {name}: {len(rows)} 行", flush=True)
            for b in rows:
                qid = b["item"]["value"].rsplit("/", 1)[-1]
                label = b.get("itemLabel", {}).get("value", qid)
                vlabel = b.get("valueLabel", {}).get("value")
                vraw = b["value"]["value"]
                # 值类型判定
                if "wikibase/entity" in b["value"]["type"] or vraw.startswith("http://www.wikidata.org/entity/Q"):
                    vtype, vtext, raw = "entity", (vlabel or vraw.rsplit("/",1)[-1]), vraw
                elif vraw.startswith("http://www.w3.org/2001/XMLSchema#"):
                    vtype, vtext, raw = ("date" if "#dateTime" in vraw else "string"), vraw, vraw
                else:
                    vtype, vtext, raw = "string", vraw, vraw
                if vtype == "string":
                    try:
                        float(vraw); vtype, vtext = "number", normalize_number(vraw)
                    except Exception:
                        pass
                if len(vtext) > 200 or not vtext:
                    continue
                key = (qid, pid)
                if key in seen:
                    conflicts.append({"fact_id": f"{qid}:{pid}", "dup_value": vtext})
                    continue
                seen.add(key)
                facts.append({
                    "fact_id": f"{qid}:{pid}",
                    "entity": {"qid": qid, "label": label, "lang": "en"},
                    "attr": {"pid": pid, "name": name, "attr_id": aid},
                    "value": {"type": vtype, "text": vtext, "raw": raw, "unit": None, "precision": None},
                    "answer": vtext,
                    "source": {"dataset": "wikidata", "dump": "api-live", "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ")},
                    "rank": "normal", "state": "ok",
                })
            time.sleep(1)
    facts.sort(key=lambda f: (f["entity"]["qid"], f["attr"]["pid"]))
    p = OUT / "facts.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for x in facts:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "facts.manifest.json").write_text(json.dumps({
        "count": len(facts), "sha256": sha, "attrs": list(ATTRS),
        "classes": list(CLASSES), "conflicts": len(conflicts)}, indent=1))
    (OUT / "conflicts.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in conflicts))
    print(f"facts={len(facts)} conflicts={len(conflicts)} sha={sha[:16]}")

if __name__ == "__main__":
    main()
