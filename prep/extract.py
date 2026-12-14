"""선화(線畫) PNG → 한 붓 경로 → 푸리에 계수(에피사이클) JSON.

1) 검은 선을 골라 뼈대(skeletonize, 폭 1 화소 중심선)로 만든다.
2) 뼈대를 그래프로 바꾼다: 갈림길·끝점 = 꼭짓점, 그 사이 화소 줄 = 변(폴리라인).
3) 연결 성분마다 홀수 차수 꼭짓점을 가까운 것끼리 짝지어 최단 경로를 한 번 더 지나게 하면(오일러화)
   모든 변을 펜을 떼지 않고 한 번에 돌 수 있다(오일러 회로). 성분 사이만 펜을 들고 건너간다.
4) 경로를 호의 길이로 고르게 M 점 뽑고 FFT → 진폭이 큰 순서로 K 개를 남긴다.

사용: py -3.12 prep/extract.py prep/source.png data/portrait.json [K]
"""
import json
import sys
from collections import defaultdict

import heapq
import networkx as nx
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize, remove_small_objects

SRC = sys.argv[1] if len(sys.argv) > 1 else 'prep/source.png'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'data/portrait.json'
K = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
M = 1 << 15            # 경로 표본 수
JUMP_W = 0.35          # 펜을 든 구간은 시간을 덜 쓴다 (길이에 곱하는 가중치)
SPUR = 7               # 이보다 짧은 끝 가지는 뼈대 잡음으로 보고 버린다

img = np.asarray(Image.open(SRC).convert('L'), dtype=np.float32)
H, W = img.shape
ink = img < 140
ink = remove_small_objects(ink, 12)
sk = skeletonize(ink)
ys, xs = np.nonzero(sk)
pix = set(zip(ys.tolist(), xs.tolist()))
OFF = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def nbrs(p):
    y, x = p
    return [(y + dy, x + dx) for dy, dx in OFF if (y + dy, x + dx) in pix]


deg = {p: len(nbrs(p)) for p in pix}
nodepix = {p for p in pix if deg[p] != 2}
# 서로 붙은 꼭짓점 화소는 하나의 갈림길로 묶는다
cluster = {}
cid = 0
for p in nodepix:
    if p in cluster:
        continue
    st = [p]; cluster[p] = cid
    while st:
        q = st.pop()
        for r in nbrs(q):
            if r in nodepix and r not in cluster:
                cluster[r] = cid; st.append(r)
    cid += 1
cpos = defaultdict(list)
for p, c in cluster.items():
    cpos[c].append(p)
cpos = {c: np.mean(v, axis=0) for c, v in cpos.items()}

G = nx.MultiGraph()
for c, xy in cpos.items():
    G.add_node(c, pos=xy)
seen = set()
for p in nodepix:
    for q in nbrs(p):
        if q in nodepix:
            continue
        if (p, q) in seen:
            continue
        path = [p, q]; prev, cur = p, q
        while cur not in nodepix:
            nx_ = [r for r in nbrs(cur) if r != prev and r not in path[-3:]]
            if not nx_:
                break
            # 다음 화소: 꼭짓점이 붙어 있으면 그쪽, 아니면 아무 이웃
            nxt = next((r for r in nx_ if r in nodepix), nx_[0])
            prev, cur = cur, nxt; path.append(cur)
        seen.add((path[1], path[0])); seen.add((path[-2], path[-1]))
        for a, b in zip(path, path[1:]):
            seen.add((a, b)); seen.add((b, a))
        if cur not in nodepix:
            continue
        a, b = cluster[path[0]], cluster[cur]
        G.add_edge(a, b, pts=np.array(path, dtype=np.float32), w=len(path))
# 갈림길 없는 고리 (단추 구멍 같은 동그라미)
used = set(p for e in G.edges(data=True) for p in map(tuple, e[2]['pts'].astype(int).tolist()))
for p in pix:
    if p in used or p in nodepix:
        continue
    loop = [p]; used.add(p); prev, cur = None, p
    while True:
        nx_ = [r for r in nbrs(cur) if r != prev and r not in used]
        if not nx_:
            break
        prev, cur = cur, nx_[0]; loop.append(cur); used.add(cur)
    if len(loop) < 10:
        continue
    loop.append(loop[0])
    c = cid; cid += 1
    G.add_node(c, pos=np.array(loop[0], dtype=np.float32))
    G.add_edge(c, c, pts=np.array(loop, dtype=np.float32), w=len(loop))

# 짧은 끝 가지 다듬기 (여러 번)
for _ in range(3):
    rm = [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True)
          if u != v and d['w'] < SPUR and (G.degree(u) == 1 or G.degree(v) == 1)]
    G.remove_edges_from(rm)
    G.remove_nodes_from([n for n in list(G.nodes) if G.degree(n) == 0])

print('skeleton px', len(pix), 'nodes', G.number_of_nodes(), 'edges', G.number_of_edges(),
      'components', nx.number_connected_components(G))


def eulerize(C):
    """홀수 차수 꼭짓점을 그래프 거리로 가까운 것끼리 짝지어 그 경로의 변을 복제한다."""
    odd = [n for n in C.nodes if C.degree(n) % 2]
    if not odd:
        return C
    C = nx.MultiGraph(C)
    simple = nx.Graph()
    for u, v, d in C.edges(data=True):
        if u == v:
            continue
        if not simple.has_edge(u, v) or simple[u][v]['w'] > d['w']:
            simple.add_edge(u, v, w=d['w'])
    oddset = set(odd)
    # 각 홀수 꼭짓점에서 가까운 홀수 꼭짓점 후보 (다익스트라, 일정 거리까지)
    cand = []
    for s in odd:
        dist, paths = nx.single_source_dijkstra(simple, s, cutoff=600, weight='w')
        for t, dv in dist.items():
            if t != s and t in oddset and str(s) < str(t):
                cand.append((dv, s, t, paths[t]))
    cand.sort(key=lambda z: z[0])
    done = set()
    for dv, s, t, pth in cand:
        if s in done or t in done:
            continue
        done.add(s); done.add(t)
        for a, b in zip(pth, pth[1:]):
            best = min((d for k, d in C[a][b].items()), key=lambda d: d['w'])
            C.add_edge(a, b, pts=best['pts'], w=best['w'])
    rest = [n for n in odd if n not in done]
    # 남은 것: 아무 경로로라도 짝짓기
    while len(rest) >= 2:
        s = rest.pop()
        dist, paths = nx.single_source_dijkstra(simple, s, weight='w')
        t = min(rest, key=lambda r: dist.get(r, 1e18)); rest.remove(t)
        pth = paths[t]
        for a, b in zip(pth, pth[1:]):
            best = min((d for k, d in C[a][b].items()), key=lambda d: d['w'])
            C.add_edge(a, b, pts=best['pts'], w=best['w'])
    return C


def circuit_points(C, start):
    out = []
    for u, v, k in nx.eulerian_circuit(C, source=start, keys=True):
        d = C[u][v][k]; pts = d['pts']
        pu = C.nodes[u]['pos']
        # 폴리라인 방향 맞추기
        if np.linalg.norm(pts[0] - pu) > np.linalg.norm(pts[-1] - pu):
            pts = pts[::-1]
        out.append(pts if not out else pts[1:])
    return np.concatenate(out)


comps = [G.subgraph(c).copy() for c in nx.connected_components(G)]
comps = [c for c in comps if sum(d['w'] for *_, d in c.edges(data=True)) >= 14]
# 위(머리)부터 시작해서 가장 가까운 성분으로 건너간다
route, pen = [], []
cur = np.array([0.0, W / 2])
left = list(range(len(comps)))
while left:
    best = None
    for i in left:
        for n, d in comps[i].nodes(data=True):
            dd = np.linalg.norm(d['pos'] - cur)
            if best is None or dd < best[0]:
                best = (dd, i, n)
    _, i, n = best
    left.remove(i)
    E = eulerize(comps[i])
    pts = circuit_points(E, n)
    route.append(pts); pen.append(np.ones(len(pts), bool))
    cur = pts[-1]
P = []; PEN = []
for k, (pts, pn) in enumerate(zip(route, pen)):
    if P:
        a, b = P[-1], pts[0]
        n = max(2, int(np.linalg.norm(b - a) / 3))
        for s in np.linspace(0, 1, n)[1:-1]:
            P.append(a + (b - a) * s); PEN.append(False)
        PEN[-1] = False if PEN else False
    for q in pts:
        P.append(q); PEN.append(True)
# 처음으로 돌아가며 닫기
a, b = P[-1], P[0]
for s in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 3)))[1:-1]:
    P.append(a + (b - a) * s); PEN.append(False)
P = np.array(P, dtype=np.float64); PEN = np.array(PEN)
# 펜 상태는 '선분' 단위: i→i+1 이 둘 다 펜을 댄 점이면 그린다
seg_pen = PEN & np.roll(PEN, -1)
seglen = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
wlen = seglen * np.where(seg_pen, 1.0, JUMP_W)
cum = np.concatenate([[0], np.cumsum(wlen)])
T = cum[-1]
u = np.arange(M) / M * T
idx = np.searchsorted(cum, u, side='right') - 1
fr = (u - cum[idx]) / np.maximum(wlen[idx], 1e-9)
nxt = (idx + 1) % len(P)
S = P[idx] + (P[nxt] - P[idx]) * fr[:, None]
spen = seg_pen[idx]
# 화면 좌표: 가운데가 원점, 위가 +y, 긴 변의 반이 1
sc = 1.0 / (max(H, W) / 2)
z = (S[:, 1] - W / 2) * sc - 1j * (S[:, 0] - H / 2) * sc
print('path pts', len(P), 'pen-down %.1f%%' % (100 * spen.mean()), 'jumps', len(route) - 1)

c = np.fft.fft(z) / M
freq = np.fft.fftfreq(M, 1 / M).astype(int)
order = np.argsort(-np.abs(c))
keep = order[:K]
# 재구성 오차 (펜 댄 곳)
for kk in (500, 1000, 2000, 3000, 5000):
    kk = min(kk, M)
    sel = order[:kk]
    zr = np.zeros(M, complex)
    zr[sel] = c[sel] * M
    rec = np.fft.ifft(zr)
    err = np.abs(rec - z)[spen]
    print('K=%5d  mean err %.2f px  p95 %.2f px' % (kk, err.mean() / sc, np.percentile(err, 95) / sc))

# 펜 상태 RLE (표본 단위)
runs = []
v0, n0 = bool(spen[0]), 0
for b in spen:
    if bool(b) == v0:
        n0 += 1
    else:
        runs.append(n0); v0 = bool(b); n0 = 1
runs.append(n0)
data = {
    'M': M, 'K': int(K), 'penStart': bool(spen[0]), 'penRuns': runs,
    'aspect': W / H,
    'c': [[int(freq[i]), round(float(c[i].real), 7), round(float(c[i].imag), 7)] for i in keep],
}
with open(OUT, 'w', encoding='utf8') as f:
    json.dump(data, f, separators=(',', ':'))
print('wrote', OUT)

# 미리보기 그림 (펜 댄 곳만)
if '--preview' in sys.argv:
    for kk in (1000, 3000):
        sel = order[:kk]; zr = np.zeros(M, complex); zr[sel] = c[sel] * M; rec = np.fft.ifft(zr)
        im = Image.new('L', (W, H), 255)
        from PIL import ImageDraw
        dr = ImageDraw.Draw(im)
        X = rec.real / sc + W / 2; Y = -rec.imag / sc + H / 2
        for i in range(M):
            if spen[i]:
                j = (i + 1) % M
                dr.line([(X[i], Y[i]), (X[j], Y[j])], fill=0, width=2)
        im.save(OUT.replace('.json', f'_K{kk}.png'))
