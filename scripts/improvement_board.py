#!/usr/bin/env python3
"""Render the A6 improvement ledger (results/improvements/ledger.yaml) as tables and charts.

Every number is read from the archived unified-evaluation files the ledger points to; the ledger
itself holds no metrics. Differences are paired by seed (experiment seed s minus A6 seed s) and
judged with the ledger's rules. Outputs, all overwritten on each run:

  README.md      summary table, charts and per-experiment notes (GitHub view)
  board.svg      paired AP50:95 difference per seed against A6, with the seed-noise band
  per_class.svg  mean paired difference for overall metrics and each class
  curves.svg     validation AP50:95 per epoch, experiment against A6
  board.html     the same content as one page (published as the Claude artifact)
  summary.json   everything computed above

Usage: python3 scripts/improvement_board.py [--ledger PATH] [--out DIR]
Standard library plus PyYAML only, so it runs anywhere the repository is checked out.
"""
import argparse
import html
import json
import math
import statistics
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = REPO / 'results/improvements/ledger.yaml'
REPO_URL = 'https://github.com/yybinaaa/detr1'
CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']
CLASS_LABEL = {'overlap': 'overlap', 'porosity': '气孔', 'slag': '夹渣', 'spatter': '飞溅',
               'undercut': '咬边', 'weld': '合格焊缝'}
VERDICT_CLASS = {'基线': 'base', '有效提升': 'good', '待定': 'pending',
                 '无提升': 'flat', '变差': 'bad'}


# ---------------------------------------------------------------- loading
def pct(x):
    return None if x is None else 100.0 * x


def load_metrics(path):
    d = json.loads((REPO / path).read_text())
    return {'ap': pct(d['ap50_95']), 'ap50': pct(d['ap50']), 'ap75': pct(d.get('ap75')),
            'aps': pct((d.get('size_ap_1280') or {}).get('small')),
            'cls': {c: pct((d['per_class'].get(c) or {}).get('ap50_95')) for c in CLASSES}}


def load_curve(path):
    """Validation AP50:95 per epoch (percent) from a weld_only metrics.jsonl or a D-FINE log.txt."""
    values = []
    for line in (REPO / path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if 'coco_metrics' in row:
            values.append(pct(row['coco_metrics'][0]))
        elif 'test_coco_eval_bbox' in row:
            values.append(pct(row['test_coco_eval_bbox'][0]))
        else:
            raise ValueError(f'{path}: no validation AP in a row')
    return values


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    return statistics.stdev(xs) if len(xs) >= 2 else None


def verdict(diff, n, threshold, rules):
    if diff is None or n == 0:
        return '待定'
    if n >= rules['confirm_seeds']:
        return '有效提升' if diff >= threshold else '变差' if diff <= -threshold else '无提升'
    if diff >= rules['single_promote']:
        return '有效提升'
    if diff <= -rules['single_promote']:
        return '变差'
    return '无提升' if diff <= rules['single_drop'] or rules['single_drop'] >= rules['single_promote'] else '待定'


def build(ledger):
    rules = ledger['rules']
    entries = []
    for e in ledger['entries']:
        runs = {}
        for seed, r in sorted(e['runs'].items(), key=lambda kv: int(kv[0])):
            run = {'best': load_metrics(r['best']), 'last': load_metrics(r['last']) if r.get('last') else None,
                   'curve': load_curve(r['curve']) if r.get('curve') else None}
            if run['curve']:
                run['best_epoch'] = max(range(len(run['curve'])), key=run['curve'].__getitem__) + 1
            runs[int(seed)] = run
        entries.append({**{k: v for k, v in e.items() if k != 'runs'}, 'runs': runs})

    base = next(e for e in entries if e['id'] == ledger['baseline'])
    base_best = [r['best']['ap'] for r in base['runs'].values()]
    threshold = rules['confirm_k'] * sd(base_best)
    for e in entries:
        runs = e['runs']
        paired = sorted(s for s in runs if s in base['runs'])
        e['seeds'] = sorted(runs)
        e['best_mean'] = mean(r['best']['ap'] for r in runs.values())
        e['best_sd'] = sd([r['best']['ap'] for r in runs.values()])
        e['last_mean'] = mean(r['last']['ap'] if r['last'] else None for r in runs.values())
        e['paired_seeds'] = paired

        def diff(get):
            return mean(get(runs[s]) - get(base['runs'][s]) if get(runs[s]) is not None
                        and get(base['runs'][s]) is not None else None for s in paired)
        e['seed_diffs'] = {s: runs[s]['best']['ap'] - base['runs'][s]['best']['ap'] for s in paired}
        e['diff'] = {'ap': diff(lambda r: r['best']['ap']), 'ap50': diff(lambda r: r['best']['ap50']),
                     'aps': diff(lambda r: r['best']['aps']),
                     **{c: diff(lambda r, c=c: r['best']['cls'][c]) for c in CLASSES}}
        lasts = [s for s in paired if runs[s]['last'] and base['runs'][s]['last']]
        e['last_diff'] = mean(runs[s]['last']['ap'] - base['runs'][s]['last']['ap'] for s in lasts)
        if e is base:
            e['verdict'] = '基线'
        elif not e.get('verdict'):
            e['verdict'] = verdict(e['diff']['ap'], len(paired), threshold, rules)
    return {'baseline': base['id'], 'rules': rules, 'threshold': threshold,
            'base_best_mean': mean(base_best), 'base_best_sd': sd(base_best),
            'base_aps_sd': sd([r['best']['aps'] for r in base['runs'].values()]),
            'entries': entries, 'planned': ledger.get('planned', [])}


# ---------------------------------------------------------------- formatting
def f(x, digits=2, sign=False):
    if x is None:
        return '—'
    return f'{x:+.{digits}f}' if sign else f'{x:.{digits}f}'


def esc(s):
    return html.escape(str(s), quote=True)


def seeds_text(e):
    return '/'.join(str(s) for s in e['seeds'])


def ticks(lo, hi, step):
    n = int(round((hi - lo) / step))
    return [round(lo + i * step, 6) for i in range(n + 1)]


SVG_STYLE = """<style>
.bg{fill:#ffffff}.t{fill:#1d2329;font:13px sans-serif}.ts{fill:#5b6670;font:11px sans-serif}
.th{fill:#1d2329;font:600 13px sans-serif}.grid{stroke:#e3e6ea}.zero{stroke:#5b6670}
.band{fill:#e9edf1}.dot{fill:#ffffff;stroke:#2f6690;stroke-width:1.6}.mean{fill:#2f6690}
.v-good{fill:#2e7d4f}.v-bad{fill:#b3403a}.v-flat{fill:#5b6670}.v-pending{fill:#a06f12}.v-base{fill:#2f6690}
.pos{fill:#2e7d4f}.neg{fill:#b3403a}.cell{fill:#f1f3f5}.base-line{stroke:#9aa4ad;fill:none}
.exp-line{stroke:#2f6690;fill:none}.exp-line.s2{stroke:#c0702a}.frame{fill:none;stroke:#d5dae0}
.best{fill:#2f6690}.best.s2{fill:#c0702a}
</style>"""


def svg_wrap(body, w, h, standalone):
    head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">'
    if standalone:
        return head + SVG_STYLE + f'<rect class="bg" width="{w}" height="{h}"/>' + body + '</svg>'
    return f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">' + body + '</svg>'


def board_svg(data, standalone=True):
    rows = [e for e in data['entries'] if e['id'] != data['baseline']]
    thr = data['threshold']
    vals = [v for e in rows for v in e['seed_diffs'].values()] + [-thr, thr]
    lo, hi = math.floor((min(vals) - 0.2) * 2) / 2, math.ceil((max(vals) + 0.2) * 2) / 2
    step = 0.5 if hi - lo <= 4 else 1.0
    w, left, right, top, rh = 780, 250, 120, 62, 44
    x0, x1 = left, w - right
    h = top + rh * len(rows) + 34

    def x(v):
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)
    out = [f'<rect class="band" x="{x(-thr):.1f}" y="{top - 8}" width="{x(thr) - x(-thr):.1f}" height="{rh * len(rows) + 8}"/>',
           f'<text class="ts" x="{x(0):.1f}" y="{top - 14}" text-anchor="middle">灰色区间 ±{thr:.2f} 为 A6 种子噪声</text>',
           '<text class="ts" x="12" y="18">AP50:95 与 A6 的同种子差值（百分点）；○ 每个种子，◆ 平均</text>']
    for t in ticks(lo, hi, step):
        out.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 8}" y2="{top + rh * len(rows)}"/>')
        out.append(f'<text class="ts" x="{x(t):.1f}" y="{top + rh * len(rows) + 16}" text-anchor="middle">{t:+g}</text>')
    out.append(f'<line class="zero" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top - 8}" y2="{top + rh * len(rows)}"/>')
    for i, e in enumerate(rows):
        cy = top + rh * i + rh / 2
        out.append(f'<text class="th" x="12" y="{cy - 3:.1f}">{esc(e["id"])}</text>')
        out.append(f'<text class="ts" x="12" y="{cy + 13:.1f}">{esc(e["title"])}</text>')
        for s, v in e['seed_diffs'].items():
            out.append(f'<circle class="dot" cx="{x(v):.1f}" cy="{cy:.1f}" r="5"><title>seed {s}: {v:+.2f}</title></circle>')
        d = e['diff']['ap']
        if d is not None:
            px = x(d)
            out.append(f'<path class="mean" d="M{px:.1f} {cy - 7:.1f}L{px + 6:.1f} {cy:.1f}L{px:.1f} {cy + 7:.1f}L{px - 6:.1f} {cy:.1f}Z">'
                       f'<title>平均 {d:+.2f}（{len(e["seed_diffs"])} 个种子）</title></path>')
            out.append(f'<text class="ts" x="{px:.1f}" y="{cy - 10:.1f}" text-anchor="middle">{d:+.2f}</text>')
        vc = VERDICT_CLASS[e['verdict']]
        out.append(f'<text class="th v-{vc}" x="{x1 + 16}" y="{cy - 3:.1f}">{esc(e["verdict"])}</text>')
        out.append(f'<text class="ts" x="{x1 + 16}" y="{cy + 13:.1f}">{len(e["seed_diffs"])} 个种子</text>')
    return svg_wrap(''.join(out), w, h, standalone)


def per_class_svg(data, standalone=True):
    rows = [e for e in data['entries'] if e['id'] != data['baseline']]
    cols = [('ap', 'AP50:95'), ('ap50', 'AP50'), ('aps', 'AP_S')] + [(c, CLASS_LABEL[c]) for c in CLASSES]
    left, cw, rh, top, cap = 90, 74, 32, 54, 3.0
    w, h = left + cw * len(cols) + 12, top + rh * len(rows) + 30
    out = [f'<text class="ts" x="{left}" y="18">各指标与 A6 的同种子平均差值（百分点，best 权重）；颜色深浅封顶 ±{cap:g}</text>']
    for j, (_, label) in enumerate(cols):
        out.append(f'<text class="th" x="{left + cw * j + cw / 2:.1f}" y="{top - 10}" text-anchor="middle">{esc(label)}</text>')
    for i, e in enumerate(rows):
        y = top + rh * i
        out.append(f'<text class="th" x="12" y="{y + rh / 2 + 5:.1f}">{esc(e["id"])}</text>')
        for j, (key, label) in enumerate(cols):
            v, cx = e['diff'][key], left + cw * j
            out.append(f'<rect class="cell" x="{cx + 2}" y="{y + 2}" width="{cw - 4}" height="{rh - 4}" rx="3"/>')
            if v is not None:
                op = min(abs(v) / cap, 1.0) * 0.85
                out.append(f'<rect class="{"pos" if v >= 0 else "neg"}" x="{cx + 2}" y="{y + 2}" width="{cw - 4}" '
                           f'height="{rh - 4}" rx="3" fill-opacity="{op:.2f}"><title>{esc(e["id"])} {esc(label)}: {v:+.2f}</title></rect>')
            out.append(f'<text class="t" x="{cx + cw / 2:.1f}" y="{y + rh / 2 + 5:.1f}" text-anchor="middle">{f(v, sign=True)}</text>')
    aps_sd = data.get('base_aps_sd')
    out.append(f'<text class="ts" x="{left}" y="{h - 8}">AP_S：缩放到长边 1280 后面积小于 32² 的目标；'
               f'它在 A6 三个种子间的标准差就有 {f(aps_sd)}，单看这一列不可靠</text>')
    return svg_wrap(''.join(out), w, h, standalone)


def curves_svg(data, standalone=True):
    base = next(e for e in data['entries'] if e['id'] == data['baseline'])
    panels = [e for e in data['entries'] if e is not base and any(r['curve'] for r in e['runs'].values())]
    if not panels:
        return None
    allv = [v for e in [base] + panels for r in e['runs'].values() if r['curve'] for v in r['curve']]
    ylo = max(math.floor(min(v for v in allv if v > 0) / 2) * 2, math.floor(max(allv) - 10))
    yhi = math.ceil(max(allv) + 0.5)
    pw, ph, gap, cols, top = 370, 190, 20, 2, 30
    nrows = math.ceil(len(panels) / cols)
    w, h = cols * pw + (cols - 1) * gap + 20, top + nrows * (ph + 50)
    out = [f'<text class="ts" x="10" y="18">逐轮验证 AP50:95（%）：灰线为 A6 三个种子，彩线为实验，点为 best 所在轮次；纵轴从 {ylo} 截断</text>']
    for k, e in enumerate(panels):
        ox, oy = 10 + (k % cols) * (pw + gap), top + (k // cols) * (ph + 50) + 20
        px0, px1, py0, py1 = ox + 34, ox + pw - 8, oy + ph - 22, oy + 4
        n_ep = max(len(r['curve']) for e2 in (base, e) for r in e2['runs'].values() if r['curve'])

        def X(i):
            return px0 + (i / max(n_ep - 1, 1)) * (px1 - px0)

        def Y(v):
            return py0 - (min(max(v, ylo), yhi) - ylo) / (yhi - ylo) * (py0 - py1)
        out.append(f'<text class="th" x="{ox}" y="{oy - 4}">{esc(e["id"])} · {esc(e["title"])}</text>')
        out.append(f'<rect class="frame" x="{px0}" y="{py1}" width="{px1 - px0}" height="{py0 - py1}"/>')
        step = 2 if yhi - ylo <= 12 else 5
        for t in range(int(math.ceil(ylo / step) * step), int(yhi) + 1, step):
            out.append(f'<line class="grid" x1="{px0}" x2="{px1}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
                       f'<text class="ts" x="{px0 - 4}" y="{Y(t) + 4:.1f}" text-anchor="end">{t}</text>')
        for ep in (1, 40, 80, 100, n_ep):
            if ep <= n_ep:
                out.append(f'<text class="ts" x="{X(ep - 1):.1f}" y="{py0 + 14}" text-anchor="middle">{ep}</text>')
        for r in base['runs'].values():
            if r['curve']:
                pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(r['curve']))
                out.append(f'<polyline class="base-line" stroke-width="1" points="{pts}"/>')
        for idx, (s, r) in enumerate(e['runs'].items()):
            if not r['curve']:
                continue
            sc = ' s2' if idx % 2 else ''
            pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(r['curve']))
            b = r['best_epoch']
            out.append(f'<polyline class="exp-line{sc}" stroke-width="1.6" points="{pts}"><title>seed {s}</title></polyline>')
            out.append(f'<circle class="best{sc}" cx="{X(b - 1):.1f}" cy="{Y(r["curve"][b - 1]):.1f}" r="3.5">'
                       f'<title>seed {s} best：第 {b} 轮 {r["curve"][b - 1]:.2f}</title></circle>')
        legend = '，'.join(f'seed {s}' for s, r in e['runs'].items() if r['curve'])
        out.append(f'<text class="ts" x="{px0}" y="{py0 + 30}">{esc(legend)}；横轴为轮次</text>')
    return svg_wrap(''.join(out), w, h, standalone)


# ---------------------------------------------------------------- README
def link(path, rel_from):
    return Path('../' * len(rel_from.relative_to(REPO).parts) + path).as_posix()


def readme(data, out_dir, svgs):
    base = next(e for e in data['entries'] if e['id'] == data['baseline'])
    rel = out_dir
    L = ['# A6 优化实验台账', '',
         '在基线 A6（RT-DETR-R50 + 官方增强）上做过的所有优化实验，按时间顺序记录。'
         '本页由 `python3 scripts/improvement_board.py` 从 [ledger.yaml](ledger.yaml) 生成，数字全部读自各实验归档的统一评估文件，不要手改。', '',
         f'- 基线 A6：best AP50:95 **{f(data["base_best_mean"])} ± {f(data["base_best_sd"])}**（seed {seeds_text(base)}），'
         f'last {f(base["last_mean"])}。',
         f'- 差值一律按同种子配对（实验 seed s − A6 seed s），用 best 权重。',
         f'- 结论规则：新实验只跑 seed {", ".join(map(str, data["rules"]["seeds"]))}，与 A6 同种子的差值 ≥ {data["rules"]["single_promote"]} 为**有效提升**，'
         + (f'≤ −{data["rules"]["single_promote"]} 为**变差**，其余为**无提升**。'
            if data["rules"]["single_drop"] >= data["rules"]["single_promote"] else
            f'≤ {data["rules"]["single_drop"]} 为**无提升**（≤ −{data["rules"]["single_promote"]} 为**变差**），中间为**待定**（看逐类 AP 和错误分解，不补种子）。')
         + f'单种子的配对差自带约 ±0.4 的种子噪声，有效提升只说明值得继续。'
         f'已有三个种子的条目按平均差与 {f(data["threshold"])}（{data["rules"]["confirm_k"]} 倍 A6 种子标准差）比较。', '',
         '## 总表', '',
         '| 编号 | 改动 | 类别 | 重训 | 种子 | best AP50:95 | 与 A6 差（同种子） | last AP50:95 | 气孔 | 夹渣 | 飞溅 | 结论 | issue |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for e in data['entries']:
        is_base = e is base
        diffs = '' if is_base else '（' + '、'.join(f'{v:+.2f}' for v in e['seed_diffs'].values()) + '）'
        best = f(e['best_mean']) + (f' ± {f(e["best_sd"])}' if e['best_sd'] is not None else '')
        cls = [('—' if is_base else f(e['diff'][c], sign=True)) for c in ('porosity', 'slag', 'spatter')]
        issue = f'[#{e["issue"]}]({REPO_URL}/issues/{e["issue"]})' if e.get('issue') else '—'
        L.append(f'| [{e["id"]}]({link(e["report"], rel)}) | {e["title"]} | {e["category"]} | {"是" if e["retrain"] else "否"} | '
                 f'{seeds_text(e)} | {best} | {"—" if is_base else f(e["diff"]["ap"], sign=True) + diffs} | {f(e["last_mean"])} | '
                 f'{" | ".join(cls)} | **{e["verdict"]}** | {issue} |')
    L += ['', '气孔、夹渣、飞溅三列是该类 AP50:95 与 A6 的同种子平均差。', '',
          '## 与 A6 的差值', '', '![与 A6 的同种子差值](board.svg)', '',
          '## 分指标、分类别差值', '', '![分指标、分类别差值](per_class.svg)', '']
    if svgs.get('curves'):
        L += ['## 训练曲线', '', '![逐轮验证 AP](curves.svg)', '']
    L += ['## 各实验说明', '']
    for e in data['entries']:
        L.append(f'- **{e["id"]} {e["title"]}**（{e["date"]}）：{e["change"]}'
                 + (f'。{e["note"]}' if e.get('note') else '') + f'。[结果说明]({link(e["report"], rel)})')
    if data['planned']:
        L += ['', '## 候选方向（未跑）', '']
        L += [f'- **{p["title"]}**：{p["reason"]}' for p in data['planned']]
    L += ['', '## 追加新实验', '',
          '1. 结果归档后，在 `ledger.yaml` 的 `entries` 末尾追加一个条目，`runs` 指向 seed 42 的 `eval/best_metrics.json`、'
          '`eval/last_metrics.json` 和逐轮曲线。', '2. 运行 `python3 scripts/improvement_board.py`，把台账和生成的文件一起提交。', '']
    return '\n'.join(L)


# ---------------------------------------------------------------- HTML page (artifact)
PAGE_CSS = """
:root{--bg:#f5f6f7;--panel:#ffffff;--fg:#1b2127;--muted:#5a6570;--line:#dfe3e7;--soft:#ebeef1;
--accent:#2c6489;--accent2:#b8692a;--good:#2b7a4b;--bad:#b13d37;--pend:#9c6a0e;
--display:"Noto Serif SC","Songti SC",serif;--body:"Noto Sans SC","PingFang SC","Microsoft YaHei",sans-serif;
--mono:"IBM Plex Mono",ui-monospace,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#121619;--panel:#1a1f23;--fg:#e2e6e9;
--muted:#98a3ad;--line:#2c343a;--soft:#232a30;--accent:#7db0d6;--accent2:#e39a5c;--good:#5cbf86;--bad:#e2776f;
--pend:#ddb04e;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#121619;--panel:#1a1f23;--fg:#e2e6e9;--muted:#98a3ad;--line:#2c343a;--soft:#232a30;
--accent:#7db0d6;--accent2:#e39a5c;--good:#5cbf86;--bad:#e2776f;--pend:#ddb04e;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:15px/1.65 var(--body)}
.wrap{max-width:1040px;margin:0 auto;padding-block:28px 56px;padding-left:max(16px,env(safe-area-inset-left,0px));
padding-right:max(16px,env(safe-area-inset-right,0px));display:grid;gap:28px}
h1{font:600 30px/1.25 var(--display);margin:0;text-wrap:balance}
h2{font:600 19px/1.3 var(--display);margin:0 0 4px;text-wrap:balance}
p{margin:0;max-width:68ch}.muted{color:var(--muted)}.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
header{display:grid;gap:10px}
.kpis{display:flex;flex-wrap:wrap;gap:10px 28px;padding:14px 0;border-block:1px solid var(--line)}
.kpi{display:grid;gap:0}.kpi b{font:600 22px/1.2 var(--mono);font-variant-numeric:tabular-nums}
.kpi span{font-size:12px;color:var(--muted);letter-spacing:.04em}
section{display:grid;gap:10px;min-width:0}
.figure{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px;overflow-x:auto}
.chart{display:block;width:100%;height:auto;min-width:640px}
.chart .t{fill:var(--fg);font:13px var(--body)}.chart .ts{fill:var(--muted);font:11px var(--body)}
.chart .th{fill:var(--fg);font:600 13px var(--body)}.chart .grid{stroke:var(--soft)}.chart .zero{stroke:var(--muted)}
.chart .band{fill:var(--soft)}.chart .dot{fill:var(--panel);stroke:var(--accent);stroke-width:1.6}
.chart .mean{fill:var(--accent)}.chart .v-good{fill:var(--good)}.chart .v-bad{fill:var(--bad)}
.chart .v-flat{fill:var(--muted)}.chart .v-pending{fill:var(--pend)}.chart .v-base{fill:var(--accent)}
.chart .pos{fill:var(--good)}.chart .neg{fill:var(--bad)}.chart .cell{fill:var(--soft)}
.chart .base-line{stroke:var(--muted);stroke-opacity:.55;fill:none}.chart .exp-line{stroke:var(--accent);fill:none}
.chart .exp-line.s2{stroke:var(--accent2)}.chart .frame{fill:none;stroke:var(--line)}
.chart .best{fill:var(--accent)}.chart .best.s2{fill:var(--accent2)}
.tablewrap{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:13.5px;min-width:820px}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:12px;letter-spacing:.04em;white-space:nowrap}
td.r,th.r{text-align:right}tr:last-child td{border-bottom:0}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;font-weight:600;white-space:nowrap;
border:1px solid currentColor}
.v-good{color:var(--good)}.v-bad{color:var(--bad)}.v-flat{color:var(--muted)}.v-pending{color:var(--pend)}.v-base{color:var(--accent)}
.entries{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(300px,1fr))}
.entry{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:14px;display:grid;gap:6px;min-width:0}
.entry .top{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.entry .id{font:600 16px var(--mono)}.entry .meta{font-size:12px;color:var(--muted)}
a{color:var(--accent)}a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
ul.plan{margin:0;padding-left:20px;display:grid;gap:6px}
footer{font-size:12.5px;color:var(--muted);border-top:1px solid var(--line);padding-top:14px}
code{font-family:var(--mono);font-size:.92em}
"""


def page(data, svgs):
    base = next(e for e in data['entries'] if e['id'] == data['baseline'])
    exps = [e for e in data['entries'] if e is not base]
    blob = f'{REPO_URL}/blob/main/'
    counts = {}
    for e in exps:
        counts[e['verdict']] = counts.get(e['verdict'], 0) + 1
    best_gain = max(exps, key=lambda e: e['diff']['ap'] if e['diff']['ap'] is not None else -99) if exps else None
    latest = max((str(e['date']) for e in data['entries']), default='')
    H = ['<title>A6 优化实验台账</title>', '<meta name="claude:viewport-fit-sides" content="cover">',
         '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>',
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&'
         'family=Noto+Sans+SC:wght@400;600&family=Noto+Serif+SC:wght@600&display=swap">',
         f'<style>{PAGE_CSS}</style>', '<div class="wrap">', '<header>',
         '<p class="muted">焊缝缺陷检测 · RT-DETR-R50 基线 · 六类焊缝数据（1865 训练 / 349 验证）</p>',
         '<h1>A6 优化实验台账</h1>',
         '<p>在基线 A6 上做过的每一个优化实验，都和 A6 按同一个种子配对比较 best 权重的 AP50:95。'
         f'灰色区间是 A6 自身的种子波动（±{f(data["threshold"])}）。新实验只跑 seed 42，差值 ≥ {data["rules"]["single_promote"]} 才算有效提升。</p>',
         '<div class="kpis">',
         f'<div class="kpi"><b>{f(data["base_best_mean"])}<span class="muted" style="font-size:14px"> ± {f(data["base_best_sd"])}</span></b><span>A6 best AP50:95（{len(base["seeds"])} 个种子）</span></div>',
         f'<div class="kpi"><b>+{data["rules"]["single_promote"]}</b><span>有效提升线（单种子）</span></div>',
         f'<div class="kpi"><b>{len(exps)}</b><span>已完成的优化实验</span></div>',
         f'<div class="kpi"><b>{counts.get("有效提升", 0)}</b><span>有效提升</span></div>']
    if best_gain is not None:
        H.append(f'<div class="kpi"><b>{f(best_gain["diff"]["ap"], sign=True)}</b><span>差值最大的实验：{esc(best_gain["id"])}</span></div>')
    H += ['</div>', '</header>',
          '<section><h2>与 A6 的差值</h2><p class="muted">每个圆点是一个种子，菱形是平均。右侧是按台账规则得出的结论。</p>',
          f'<div class="figure">{svgs["board_inline"]}</div></section>',
          '<section><h2>分指标、分类别</h2><p class="muted">绿色为高于 A6，红色为低于 A6；颜色越深差值越大。飞溅和气孔是最难的两类。</p>',
          f'<div class="figure">{svgs["per_class_inline"]}</div></section>']
    if svgs.get('curves_inline'):
        H += ['<section><h2>训练曲线</h2><p class="muted">只有重新训练的实验有曲线。D-FINE 的逐轮验证用它自带的评估器，形状可比，数值与统一评估略有出入。</p>',
              f'<div class="figure">{svgs["curves_inline"]}</div></section>']
    H += ['<section><h2>总表</h2><div class="tablewrap"><table><thead><tr>',
          '<th>编号</th><th>改动</th><th>种子</th><th class="r">best AP50:95</th><th class="r">与 A6 差</th>'
          '<th class="r">last</th><th class="r">气孔</th><th class="r">夹渣</th><th class="r">飞溅</th><th class="r">AP_S</th><th>结论</th>',
          '</tr></thead><tbody>']
    for e in data['entries']:
        isb = e is base
        best = f(e['best_mean']) + (f' ± {f(e["best_sd"])}' if e['best_sd'] is not None else '')
        cells = [('—' if isb else f(e['diff'][k], sign=True)) for k in ('porosity', 'slag', 'spatter', 'aps')]
        H.append(f'<tr><td class="num"><a href="{blob}{esc(e["report"])}">{esc(e["id"])}</a></td><td>{esc(e["title"])}</td>'
                 f'<td class="num">{seeds_text(e)}</td><td class="r num">{best}</td>'
                 f'<td class="r num">{"—" if isb else f(e["diff"]["ap"], sign=True)}</td><td class="r num">{f(e["last_mean"])}</td>'
                 + ''.join(f'<td class="r num">{c}</td>' for c in cells)
                 + f'<td><span class="pill v-{VERDICT_CLASS[e["verdict"]]}">{esc(e["verdict"])}</span></td></tr>')
    H += ['</tbody></table></div>',
          '<p class="muted">气孔、夹渣、飞溅、AP_S 四列是与 A6 的同种子平均差（百分点）。</p></section>',
          '<section><h2>每个实验改了什么</h2><div class="entries">']
    for e in data['entries']:
        issue = f' · <a href="{REPO_URL}/issues/{e["issue"]}">issue #{e["issue"]}</a>' if e.get('issue') else ''
        per_seed = '、'.join(f'seed {s} {r["best"]["ap"]:.2f}' + (f'（第 {r["best_epoch"]} 轮）' if r.get('best_epoch') else '')
                            for s, r in e['runs'].items())
        H.append(f'<article class="entry"><div class="top"><span class="id">{esc(e["id"])}</span>'
                 f'<span class="pill v-{VERDICT_CLASS[e["verdict"]]}">{esc(e["verdict"])}</span></div>'
                 f'<div><b>{esc(e["title"])}</b></div><div class="meta">{esc(e["category"])} · {esc(e["date"])}'
                 f' · {"重新训练" if e["retrain"] else "不重训"}{issue}</div>'
                 f'<p>{esc(e["change"])}</p><p class="muted num" style="font-size:12.5px">best：{esc(per_seed)}</p>'
                 + (f'<p class="muted" style="font-size:12.5px">{esc(e["note"])}</p>' if e.get('note') else '')
                 + f'<a href="{blob}{esc(e["report"])}">结果说明</a></article>')
    H.append('</div></section>')
    if data['planned']:
        H.append('<section><h2>候选方向（还没跑）</h2><ul class="plan">'
                 + ''.join(f'<li><b>{esc(p["title"])}</b>：{esc(p["reason"])}</li>' for p in data['planned'])
                 + '</ul></section>')
    H += [f'<footer>数据来源：<a href="{blob}results/improvements/ledger.yaml">results/improvements/ledger.yaml</a> 指向的统一评估文件；'
          f'由 <code>scripts/improvement_board.py</code> 生成。最近一次结果：{esc(latest)}。</footer>', '</div>']
    return '\n'.join(H) + '\n'


# ---------------------------------------------------------------- main
def summary_json(data):
    def run(r):
        return {'best': r['best'], 'last': r['last'], 'best_epoch': r.get('best_epoch')}
    out = {k: v for k, v in data.items() if k != 'entries'}
    out['entries'] = [dict({k: v for k, v in e.items() if k != 'runs'},
                           runs={s: run(r) for s, r in e['runs'].items()}) for e in data['entries']]
    return out


def generate(ledger_path=DEFAULT_LEDGER, out_dir=None):
    ledger_path = Path(ledger_path)
    out_dir = Path(out_dir) if out_dir else ledger_path.parent
    data = build(yaml.safe_load(ledger_path.read_text()))
    svgs = {'board': board_svg(data), 'per_class': per_class_svg(data), 'curves': curves_svg(data),
            'board_inline': board_svg(data, False), 'per_class_inline': per_class_svg(data, False),
            'curves_inline': curves_svg(data, False)}
    files = {'board.svg': svgs['board'], 'per_class.svg': svgs['per_class'],
             'README.md': readme(data, ledger_path.parent.resolve(), svgs), 'board.html': page(data, svgs),
             'summary.json': json.dumps(summary_json(data), ensure_ascii=False, indent=2, default=str) + '\n'}
    if svgs['curves']:
        files['curves.svg'] = svgs['curves']
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out_dir / name).write_text(text if text.endswith('\n') else text + '\n')
    return data, files


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--ledger', default=str(DEFAULT_LEDGER))
    ap.add_argument('--out', default=None, help='output directory (default: next to the ledger)')
    a = ap.parse_args()
    data, files = generate(a.ledger, a.out)
    for e in data['entries']:
        d = '基线' if e['id'] == data['baseline'] else f"{f(e['diff']['ap'], sign=True)}（{len(e['paired_seeds'])} 个种子）"
        print(f"{e['id']:6s} best {f(e['best_mean'])}  与 A6 差 {d}  {e['verdict']}")
    print('WROTE', ', '.join(sorted(files)))


if __name__ == '__main__':
    main()
