"""Offline report. Uses only the exported CSVs. No scripts or external assets."""
import argparse
import csv
from html import escape
from pathlib import Path


NAMES={"story":"寫作","math":"數學","code":"多檔編程","2k":"2K","8k":"8K",
       "inventory":"庫存","rust":"Rust 全文","holdout":"獨立長文"}
METRICS={"prefill_tps":("Prefill","tok/s",1),"decode_tps":("Decode","tok/s",1),
         "ttft_s":("首個有效 token","秒",-1),"wall_s":("總時間","秒",-1),
         "p50_ms":("P50 間隔","ms",-1),"p95_ms":("P95 間隔","ms",-1),
         "p99_ms":("P99 間隔","ms",-1)}
STYLE="""
:root{color-scheme:light;--bg:#f6f6f1;--text:#152833;--mid:#51646d;--line:#d7e0df;--good:#046854;--red:#923713;--mild:#ebf3ef}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.55 system-ui,"Microsoft JhengHei",sans-serif}
main{max-width:1170px;margin:auto;padding:38px 4% 65px}p{max-width:82ch;margin:.45em 0 1em;color:var(--mid)}a{color:var(--good);text-underline-offset:.19em}
h1{font-size:clamp(27px,4vw,43px);letter-spacing:-.025em;line-height:1.18;margin:16px 0}
h2{font-size:24px;margin:38px 0 7px}.tag{font-weight:650;font-size:13px;letter-spacing:.09em;color:var(--good)}
nav{display:flex;gap:16px;flex-wrap:wrap;font-size:14px}details{background:#fff;border:1px solid var(--line);border-radius:9px;margin:10px 0;overflow:hidden}
summary{cursor:pointer;padding:12px 16px;font-weight:650;color:#153e42}summary:hover,summary:focus-visible{background:var(--mild)}summary span{float:right;color:var(--mid);font-size:14px;font-weight:400}
.scroll{overflow-x:auto}table{width:100%;font-size:14px;white-space:nowrap;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:9px 11px;border-top:1px solid var(--line)}th{font-weight:550;color:var(--mid);background:#f3f6f4}
th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:#fcfdfc}
tbody tr:hover,tbody tr:hover td:first-child{background:#eef5f1}.good{color:var(--good)}.worse{color:var(--red)}.unknown{color:var(--mid)}
.range{height:14px;width:120px;position:relative;background:linear-gradient(to right,#edf2f0 49.6%,#96a6a2 49.6%,#96a6a2 50.4%,#edf2f0 50.4%);border-radius:3px}
.range i,.range b{position:absolute;display:block;background:currentColor}.range i{top:5px;height:4px;opacity:.55}.range b{top:2px;width:3px;height:10px}
.note{font-size:13px;margin:10px 16px}footer{margin-top:30px;border-top:1px solid var(--line);padding-top:18px}
@media print{main{padding:0}.scroll{overflow:visible}table{font-size:10px}td,th{padding:3px}.range{width:50px}}
"""


def read(folder,name):
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as fp:
        return list(csv.DictReader(fp))


def number(x,percent=False):
    if x in ("N/A",None,""):
        return "N/A"
    return f"{float(x):+.2f}%" if percent else f"{float(x):,.3f}"


def table(headers,body):
    head="".join(f"<th>{escape(s)}</th>" for s in headers)
    content="".join("<tr>"+"".join(f"<td>{s}</td>" for s in line)+"</tr>" for line in body)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{content}</tbody></table></div>'


def plot(row,limit,style):
    if row["pct_median"]=="N/A":
        return "N/A"
    x,y,z=[50+49*float(row["pct_"+k])/limit for k in ("min","median","max")]
    return (f'<div class="range {style}"><i style="left:{x:.2f}%;width:{z-x:.2f}%"></i>'
            f'<b style="left:calc({y:.2f}% - 1px)"></b></div>')


def metric(data,key,counts):
    label,unit,direction=METRICS[key]
    values={v["task"]:v for v in data if v["metric"]==key and int(v["attempted"])}
    extent=max([1]+[abs(float(v["pct_"+k])) for v in values.values() for k in ("min","max")
                    if v["pct_"+k]!="N/A"])
    body=[]
    for task,title in NAMES.items():
        if task not in values:
            continue
        r=values[task]
        n=int(r["valid"])
        if r["completed"]!="True" or r["pct_median"]=="N/A":
            style,note="unknown","不足四對" if n<4 else ("未完成" if r["completed"]!="True" else "基準為零")
        elif r["sign"] not in ("positive","negative"):
            style,note="unknown","方向不一"
        else:
            faster=direction*float(r["pct_median"])>0
            style,note=("good","同向改善") if faster else ("worse","同向倒退")
        value=number(r["pct_median"],True)
        body.append([title,counts[task],str(n),number(r["a_median"]),number(r["b_median"]),
                     f'<strong class="{style}">{value}</strong>',plot(r,extent,style),
                     f'{number(r["pct_min"],True)} 至 {number(r["pct_max"],True)}',
                     f'{r["same_ids"]}/{n}',f'<span class="{style}">{note}</span>'])
    panel=table(["題目","輸入","有效對","A 中位","B 中位","配對變化","範圍","最小至最大","ID 一致","方向"],body)
    opening=" open" if key=="prefill_tps" else ""
    return (f'<details{opening}><summary>{label} <span>{unit}　{"愈高愈好" if direction>0 else "愈低愈好"}</span></summary>'
            f'{panel}<p class="note">圖中央係 0，左右端分別係 −{extent:.1f}% 同 +{extent:.1f}%。粗點係配對百分比中位數。</p></details>')


def runtime(runs, placements):
    fixed={r["fixed_mib"] for r in placements if r.get("fixed_mib", "N/A")!="N/A"}
    info=[]
    if fixed:
        original={r["original_mib"] for r in placements}
        experts={r["vram_experts"] for r in placements}
        if len(fixed)!=1 or len(original)!=1 or len(experts)!=1:
            raise ValueError("multiple fixed configurations")
        info.append(f'<p><strong>獨立固定配置</strong>　原本 {int(next(iter(original))):,} MiB 嘅速度檢查超出即時顯存預算。兩邊同用 {int(next(iter(fixed))):,} MiB，常駐 {int(next(iter(experts))):,} 個專家。呢組無法代表原 Auto。</p>')
    active=sorted({r["active"] for r in runs if r["side"]=="B" and r["active"]!="N/A"})
    if active:
        info.append(f'<p>候選實際啟動嘅模組　<code>{escape(" / ".join(active))}</code>。投影用 FP16 WMMA，INT8 草稿 K/V 另行測試。</p>')
    return "".join(info)


def counters(runs):
    verified=[r for r in runs if r["verified"]=="nonzero counters"]
    if not verified:
        return ""
    def ratio(x):
        return "N/A" if x=="N/A" else f"{100*float(x):.2f}%"
    rows=[]
    for r in sorted(verified,key=lambda row:(list(NAMES).index(row["task"]),int(row["pair"]),row["side"])):
        rows.append([NAMES[r["task"]],escape(r["pair"]+r["side"]),escape(r["proposed"]),escape(r["accepted"]),
                     ratio(r["acceptance"]),ratio(r["prefill_hit_rate"]),ratio(r["cache_hit_rate"]),
                     number(r["decode_mapped_gb_per_tok"])])
    return ('<details><summary>提議、接納同專家命中</summary>'
            +table(["題目","配對","提議","接納","接納率","Prefill 命中","Decode 命中","映射 GB/token"],rows)
            +'<p class="note">數字來自 worker 計數。映射量係軟件估算，實體 PCIe 流量未量度。</p></details>')


def page(folder):
    data=read(folder,"summary")
    pairs=read(folder,"pairs")
    rows=read(folder,"runs")
    placements=read(folder,"placement")
    out=['<!doctype html><html lang="zh-HK"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
         '<title>Spud ｜ 跨模型共用 kernel 實測</title>',f'<style>{STYLE}</style><main>',
         '<div class="tag">SPUD　/　RX 9070 XT　/　GFX1201　/　隔離研究</div>',
         '<h1>共用 kernel 嘅實際收益</h1>',
         '<p>每組 A 同 B 使用同一個執行檔同一份固定配置。A 關閉新模組，B 開啟入圍路徑。每對變化按 (B/A − 1) × 100% 計，先配對再取中位數。點開指標睇詳細數據。</p>',
         '<nav><a href="../../rdna4-shared.md">研究記錄</a><a href="runs.csv">逐次量度</a><a href="pairs.csv">配對差值</a><a href="summary.csv">波動同次序</a><a href="exclusions.csv">排除原因</a></nav>']
    for name in sorted({r["series"] for r in data}):
        subset=[r for r in data if r["series"]==name]
        ps=[r for r in pairs if r["series"]==name]
        runs=[r for r in rows if r["series"]==name and r["task"]!="warm"]
        counts={r["task"]:f'{int(r["prompt"]):,}' for r in runs}
        title="Muse · IQ3_XXS" if "muse" in name else "NemoChonk Nano · IQ2_S"
        meta=runs[0]
        out.append(f'<h2>{title}　{escape(name.split("/")[0].upper())}</h2>')
        out.append(f'<p>模式 {escape(meta["mode"])}　·　KV Q8　·　context {int(meta["ctx"]):,}　·　每批 {int(meta["tile"]):,} 行</p>')
        out.append(runtime(runs,[r for r in placements if r["series"]==name]))
        for key in METRICS:
            out.append(metric(subset,key,counts))
        out.append(counters(runs))
        seq=[]
        for r in ps:
            seq.append([NAMES[r["task"]],r["pair"],r["order"],r["delivered_a"],r["delivered_b"],
                        number(r["prefill_tps_pct"],True),number(r["decode_tps_pct"],True),
                        number(r["ttft_s_pct"],True),number(r["wall_s_pct"],True),
                        {"True":"相同","False":"不同"}.get(r["same_ids"],"N/A"),
                        "有效" if r["status"]=="recorded" else escape(r["status"])])
        out.append('<details><summary>每對嘅交付長度同差值</summary>'+table(
            ["題目","對次","次序","A 交付","B 交付","Prefill","Decode","TTFT","總時間","ID","狀態"],seq)+'</details>')
    out.extend(['<h2>點樣解讀</h2>',
        '<p>每次重新載入同預熱，量度請求嘅快取重用為零。Decode 用交付數減一，除以第一至最後一個有效輸出之間嘅秒數。ID 比較用 worker 嘅完整 token 雜湊。輸出長度有變時，總時間只反映當次請求。</p>',
        '<p>同向表示四對差值方向相同，未扣除系統噪音。少於四對嘅項目只列觀察值。獨立長文重播同一輪題目，不能當成多條獨立品質樣本。呢次研究冇改正式 Auto。</p>',
        '<footer><nav><a href="gates.csv">專案速度檢查</a><a href="placement.csv">權重放置</a><a href="dispatch.csv">實際分派</a><a href="micro.csv">獨立 kernel</a><a href="attention-checks.csv">注意力回歸</a></nav></footer></main></html>'])
    (folder/"index.html").write_text("\n".join(out),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    page(parser.parse_args().folder)
