"""抓取 learn.microsoft.com 的 Windows 命令参考（CMD）。"""
import json, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from html import unescape

OUT = Path("/home/antionair/pkm_experiment/data/psdocs")
BASE = "https://learn.microsoft.com"
IDX = f"{BASE}/en-us/windows-server/administration/windows-commands/windows-commands"

def get(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            if i == tries - 1:
                return None
            time.sleep(2)

def strip(h):
    h = re.sub(r"<[^>]+>", "", h)
    return unescape(h).strip()

def main():
    idx = get(IDX)
    if not idx:
        print("index fail"); return
    links = sorted({l for l in re.findall(r'href="([a-z0-9\-]+)"', idx)
                    if l not in ("windows-commands",)})
    print("commands:", len(links), flush=True)
    def one(name):
        html = get(f"{BASE}/en-us/windows-server/administration/windows-commands/{name}", tries=1)
        if not html:
            return None
        h1 = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S)
        title = strip(h1.group(1)) if h1 else name
        m = re.search(r'<meta name="description" content="([^"]*)"', html)
        desc = unescape(m.group(1)) if m else ""
        pres = [strip(p) for p in re.findall(r"<pre[^>]*>(.*?)</pre>", html, re.S)]
        syntax = pres[0] if pres else ""
        examples = [{"title": "", "desc": "", "code": p} for p in pres[1:4]]
        if title and syntax:
            return {"module": "cmd", "name": title.split()[0], "desc": desc,
                    "syntax": syntax[:1200], "examples": examples}
        return None
    entries = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(one, links)):
            if r:
                entries.append(r)
            if i % 100 == 0:
                print(i, len(entries), flush=True)
    entries = list(entries)
    (OUT / "cmd_commands.json").write_text(json.dumps(entries, ensure_ascii=False))
    print("total", len(entries), flush=True)

if __name__ == "__main__":
    main()
