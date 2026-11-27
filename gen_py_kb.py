"""Python 常用知识：内置函数 + 标准库 + 常用三方库（同 ps/cmd 的表格式）。"""
import json
from pathlib import Path

E = []
def add(name, desc, syntax, examples):
    E.append({"module": "python", "name": name, "desc": desc, "syntax": syntax,
              "examples": [{"title": "示例", "desc": "", "code": ex} for ex in examples]})

add("print", "输出到标准输出，可指定分隔符/结尾/文件", "print(*objects, sep=' ', end='\\n', file=sys.stdout, flush=False)",
    ["print('hello')", "print('a', 'b', sep='-')", "print('x', end='')"])
add("len", "返回对象长度（字符串/列表/字典等）", "len(obj) -> int", ["len('abc')  # 3", "len([1,2,3])  # 3"])
add("range", "生成整数序列，常用于循环", "range(stop) | range(start, stop[, step])",
    ["for i in range(3): print(i)", "list(range(1, 10, 2))"])
add("enumerate", "遍历时同时拿到索引和值", "enumerate(iterable, start=0)", ["for i, v in enumerate(['a','b']): print(i, v)"])
add("zip", "把多个可迭代对象按位置打包", "zip(*iterables)", ["for a, b in zip([1,2], ['x','y']): print(a, b)"])
add("sorted", "返回排序后的新列表，可指定 key/reverse", "sorted(iterable, key=None, reverse=False)",
    ["sorted([3,1,2])", "sorted(words, key=len, reverse=True)"])
add("map", "对每个元素应用函数，返回迭代器", "map(func, iterable)", ["list(map(str, [1,2,3]))"])
add("filter", "按条件过滤元素，返回迭代器", "filter(func, iterable)", ["list(filter(lambda x: x>1, [1,2,3]))"])
add("open", "打开文件，务必指定 encoding", "open(file, mode='r', encoding=None, errors=None)",
    ["with open('a.txt', encoding='utf-8') as f: print(f.read())",
     "with open('out.txt', 'w', encoding='utf-8') as f: f.write('hi')"])
add("isinstance", "判断对象类型", "isinstance(obj, classinfo) -> bool", ["isinstance(1, int)  # True"])
add("type", "返回对象类型", "type(obj)", ["type('a')  # <class 'str'>"])
add("int", "转整数，可指定进制", "int(x, base=10)", ["int('42')", "int('ff', 16)"])
add("str", "转字符串", "str(obj)", ["str(42)", "'%s' % 42"])
add("dict", "创建字典", "dict(**kwargs) | dict(mapping)", ["d = dict(a=1, b=2)", "d.get('a')"])
add("set", "创建集合（去重）", "set(iterable)", ["set([1,1,2])  # {1, 2}"])
add("sum", "求和，可指定起始值", "sum(iterable, start=0)", ["sum([1,2,3])  # 6"])
add("max", "取最大值，可指定 key", "max(iterable, key=None, default=None)", ["max([1,3,2])", "max(words, key=len)"])
add("min", "取最小值，可指定 key", "min(iterable, key=None, default=None)", ["min([1,3,2])"])
add("any", "是否有任一为真", "any(iterable) -> bool", ["any([False, True])  # True"])
add("all", "是否全部为真", "all(iterable) -> bool", ["all([True, True])  # True"])
add("round", "四舍五入，可指定小数位", "round(number, ndigits=0)", ["round(3.14159, 2)  # 3.14"])
add("format", "字符串格式化", "str.format(*args, **kwargs)", ["'{} {}'.format('a', 1)", "'{name}'.format(name='x')"])
add("repr", "返回对象的可打印表示（调试用）", "repr(obj)", ["repr('a')  # \"'a'\""])
add("os.path.join", "拼接路径（跨平台）", "os.path.join(path, *paths)", ["os.path.join('dir', 'a.txt')"])
add("os.listdir", "列出目录内容", "os.listdir(path='.')", ["os.listdir('.')"])
add("os.makedirs", "递归创建目录，已存在则报错（exist_ok 可忽略）", "os.makedirs(name, exist_ok=False)", ["os.makedirs('a/b', exist_ok=True)"])
add("os.walk", "递归遍历目录树", "os.walk(top)", ["for root, dirs, files in os.walk('.'): print(root, files)"])
add("os.remove", "删除文件", "os.remove(path)", ["os.remove('a.txt')"])
add("os.rename", "重命名/移动", "os.rename(src, dst)", ["os.rename('a.txt', 'b.txt')"])
add("os.getcwd", "当前工作目录", "os.getcwd() -> str", ["os.getcwd()"])
add("os.environ", "环境变量（类字典）", "os.environ[key] | os.environ.get(key, default)", ["os.environ.get('PATH')"])
add("sys.argv", "命令行参数列表（含脚本名）", "sys.argv -> list[str]", ["python a.py x y  # sys.argv == ['a.py','x','y']"])
add("sys.path", "模块搜索路径（可 append）", "sys.path -> list[str]", ["sys.path.insert(0, './lib')"])
add("sys.exit", "退出程序，可带返回码", "sys.exit(code=0)", ["sys.exit(1)"])
add("json.loads", "JSON 字符串 → Python 对象", "json.loads(s)", ["json.loads('{\"a\": 1}')"])
add("json.dumps", "Python 对象 → JSON 字符串", "json.dumps(obj, ensure_ascii=False, indent=None)",
    ["json.dumps({'a': 1}, ensure_ascii=False)"])
add("json.load", "从文件读 JSON", "json.load(fp)", ["json.load(open('a.json', encoding='utf-8'))"])
add("json.dump", "写 JSON 到文件", "json.dump(obj, fp, ensure_ascii=False, indent=2)", ["json.dump(d, open('a.json','w'), ensure_ascii=False)"])
add("re.search", "在字符串中搜索（返回第一个匹配）", "re.search(pattern, string)", ["re.search(r'\\d+', 'abc123')"])
add("re.findall", "找出所有匹配", "re.findall(pattern, string)", ["re.findall(r'\\d+', 'a1b22')  # ['1','22']"])
add("re.sub", "替换匹配", "re.sub(pattern, repl, string, count=0)", ["re.sub(r'\\s+', ' ', 'a  b')"])
add("re.match", "从开头匹配", "re.match(pattern, string)", ["re.match(r'\\w+', 'abc')"])
add("re.compile", "预编译正则（重复使用更快）", "re.compile(pattern, flags=0)", ["p = re.compile(r'\\d+'); p.findall('a1')"])
add("pathlib.Path", "面向对象的路径操作", "Path(*pathsegments)",
    ["from pathlib import Path", "p = Path('dir/a.txt'); p.name, p.stem, p.suffix"])
add("Path.read_text", "读文本（默认 utf-8）", "Path.read_text(encoding=None)", ["Path('a.txt').read_text(encoding='utf-8')"])
add("Path.write_text", "写文本", "Path.write_text(data, encoding=None)", ["Path('a.txt').write_text('hi', encoding='utf-8')"])
add("Path.glob", "按通配符找文件", "Path.glob(pattern)", ["list(Path('.').glob('*.py'))", "list(Path('.').rglob('*.log'))"])
add("Path.exists", "路径是否存在", "Path.exists() -> bool", ["Path('a.txt').exists()"])
add("subprocess.run", "执行外部命令（推荐）", "subprocess.run(args, capture_output=False, text=False, check=False, shell=False)",
    ["subprocess.run(['dir'], shell=True, capture_output=True, text=True)"])
add("subprocess.check_output", "执行命令并返回输出", "subprocess.check_output(args, text=True, shell=False)", ["subprocess.check_output(['git','status'], text=True)"])
add("argparse.ArgumentParser", "命令行参数解析", "ArgumentParser(description=None)",
    ["p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=1); a = p.parse_args()"])
add("logging.basicConfig", "配置日志", "logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')",
    ["import logging; logging.basicConfig(level=logging.INFO); logging.info('hi')"])
add("csv.reader", "读 CSV", "csv.reader(f)", ["for row in csv.reader(open('a.csv', encoding='utf-8')): print(row)"])
add("csv.writer", "写 CSV", "csv.writer(f)", ["w = csv.writer(open('a.csv','w',newline='',encoding='utf-8')); w.writerow(['a','b'])"])
add("datetime.now", "当前时间", "datetime.datetime.now()", ["from datetime import datetime; datetime.now().isoformat()"])
add("time.sleep", "暂停若干秒", "time.sleep(secs)", ["time.sleep(0.5)"])
add("time.time", "当前时间戳（秒）", "time.time() -> float", ["time.time()"])
add("random.choice", "从序列随机取一个", "random.choice(seq)", ["random.choice(['a','b'])"])
add("random.randint", "随机整数（含两端）", "random.randint(a, b)", ["random.randint(1, 10)"])
add("shutil.copy", "复制文件", "shutil.copy(src, dst)", ["shutil.copy('a.txt', 'b.txt')"])
add("shutil.rmtree", "递归删除目录（慎用）", "shutil.rmtree(path, ignore_errors=False)", ["shutil.rmtree('tmp', ignore_errors=True)"])
add("glob.glob", "按通配符找文件", "glob.glob(pattern, recursive=False)", ["glob.glob('**/*.py', recursive=True)"])
add("requests.get", "HTTP GET（第三方库）", "requests.get(url, params=None, timeout=None)", ["r = requests.get('https://example.com', timeout=10); r.text"])
add("requests.post", "HTTP POST（第三方库）", "requests.post(url, json=None, data=None, timeout=None)", ["requests.post('https://api.x.com', json={'a':1}, timeout=10)"])
add("pandas.read_csv", "读 CSV 为 DataFrame（第三方）", "pandas.read_csv(filepath_or_buffer, encoding=None)", ["df = pd.read_csv('a.csv', encoding='utf-8')"])
add("pandas.to_csv", "DataFrame 写 CSV", "DataFrame.to_csv(path_or_buf, index=False, encoding=None)", ["df.to_csv('out.csv', index=False, encoding='utf-8')"])
add("numpy.array", "创建数组（第三方）", "numpy.array(object, dtype=None)", ["np.array([1,2,3])"])
add("numpy.mean", "求均值", "numpy.mean(a, axis=None)", ["np.mean([1,2,3])"])
add("threading.Thread", "启动线程", "Thread(target=fn, args=(), daemon=None)", ["t = threading.Thread(target=f); t.start(); t.join()"])

out = Path("/home/antionair/pkm_experiment/data/psdocs/py_kb.json")
out.write_text(json.dumps(E, ensure_ascii=False))
print("python entries:", len(E), "->", out)
