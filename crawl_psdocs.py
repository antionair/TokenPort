"""抓取 learn.microsoft.com 上的 PowerShell cmdlet 文档：语法/描述/示例。"""
import json, re, time, urllib.request
from pathlib import Path
from html import unescape

OUT = Path("/home/antionair/pkm_experiment/data/psdocs")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://learn.microsoft.com"
MODULES = [
    "microsoft.powershell.management", "microsoft.powershell.utility",
    "microsoft.powershell.core", "microsoft.powershell.security",
    "microsoft.powershell.diagnostics", "microsoft.powershell.archive",
    "microsoft.powershell.host", "microsoft.powershell.operations",
]

def get(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            if i == tries - 1:
                return None
            time.sleep(2)

def strip(h):
    h = re.sub(r"<[^>]+>", "", h)
    return unescape(h).strip()

def parse(text):
    syn = []
    pres = re.findall(r"<pre[^>]*>(.*?)</pre>", text, re.S)
    for p in pres:
        t = strip(p)
        if t and ("-" in t) and len(t) < 3000:
            syn.append(t)
    syn = syn[:1] if syn else []
    m = re.search(r'<meta name="description" content="([^"]*)"', text)
    desc = unescape(m.group(1)) if m else ""
    h1 = re.search(r"<h1[^>]*>(.*?)</h1>", text, re.S)
    name = strip(h1.group(1)) if h1 else ""
    ex = []
    for m in re.finditer(r'<h3 id="example-[^"]*"[^>]*>(.*?)</h3>(.*?)(?=<h3 id="example-|$)', text, re.S):
        title = strip(m.group(1))
        chunk = m.group(2)
        code = [strip(c) for c in re.findall(r"<pre[^>]*><code[^>]*>(.*?)</code></pre>", chunk, re.S)]
        pdesc = re.search(r"<p>(.*?)</p>", chunk, re.S)
        ex.append({"title": title, "desc": strip(pdesc.group(1)) if pdesc else "",
                   "code": "\n".join(code)[:800]})
        if len(ex) >= 3:
            break
    return name, desc, syn, ex

def main():
    entries = []
    seen = set()
    for mod in MODULES:
        idx = get(f"{BASE}/en-us/powershell/module/{mod}/?view=powershell-7.4")
        if not idx:
            print("index fail", mod, flush=True); continue
        links = re.findall(r'href="([a-z0-9\.\-]+)\?view=powershell-7\.[0-9]"', idx)
        links = sorted({l for l in links if l not in ("overview",)})
        print(f"{mod}: {len(links)} pages", flush=True)
        for l in links:
            key = l
            if key in seen:
                continue
            seen.add(key)
            html = get(f"{BASE}/en-us/powershell/module/{mod}/{l}?view=powershell-7.4")
            if not html:
                continue
            name, desc, syn, ex = parse(html)
            if name and syn:
                entries.append({"module": mod, "name": name, "desc": desc, "syntax": syn[0], "examples": ex})
            time.sleep(0.2)
        time.sleep(0.5)
    (OUT / "ps_cmdlets.json").write_text(json.dumps(entries, ensure_ascii=False))
    print("total", len(entries), flush=True)

if __name__ == "__main__":
    main()
