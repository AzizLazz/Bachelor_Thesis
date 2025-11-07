import sys, json, io
in_path, out_path, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
with io.open(in_path, 'r', encoding='utf-8') as f:
    first = f.read(1); f.seek(0)
    if first == '[':
        data = json.load(f)
        sub = [obj for i, obj in enumerate(data) if i % k == 0]
        with io.open(out_path, 'w', encoding='utf-8') as o:
            json.dump(sub, o, ensure_ascii=False)
    else:
        with io.open(out_path, 'w', encoding='utf-8') as o:
            for i, line in enumerate(f):
                if i % k == 0:
                    o.write(line)
