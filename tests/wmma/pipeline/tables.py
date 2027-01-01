"""Render the report tables from published CSVs, without remeasuring any request."""
import csv
from pathlib import Path
from statistics import median
import sys

NAMES = dict(story="寫作",math="數學",code="編程",rust="Rust 70K",holdout="獨立長文",
             **{"2k":"2K","8k":"8K"})
ORDER = ("story","math","code","2k","8k","rust","holdout")


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def number(value, digits=1, scale=1):
    return "N/A" if value in (None,"N/A","") else f"{float(value)*scale:,.{digits}f}"


def change(row, flag=True):
    v=row.get("pct_median")
    if not v or v=="N/A":
        return "N/A"
    value=f"{float(v):+.2f}%"
    if flag and row["direction"] not in ("positive","negative"):
        value+="⋆"
    return value


def table(headers, rows):
    return "\n".join("| "+" | ".join(cells)+" |" for cells in
                      [headers,["---"]+["---:"]*(len(headers)-1),*rows])+"\n\n"


def render(root,tag):
    runs=read(root/(tag+"-tasks.csv"))
    summary=read(root/(tag+"-summary.csv"))
    idx={(r["arm"],r["task"]):r for r in runs}
    compare={(r["variant"],r["task"],r["metric"]):r for r in summary}
    timing, perf, latency, memory, pending, component = [],[],[],[],[],[]
    for prompt in ORDER:
        task=NAMES[prompt]
        a,f=(idx[k,prompt] for k in ("A","F"))
        p=compare["F",prompt,"prefill_tps"]
        def side(field,d=1,scale=1):
            return "／".join(number(r[field],d,scale) for r in (a,f))
        def shift(key):
            return change(compare["F",prompt,key])
        if tag=="sensitivity":
            component.append([task,*[change(compare[arm,prompt,"prefill_tps"]) for arm in "QGSHF"]])
        timing.append([task,number(a["prompt"],0),number(f["delivered"],0),side("prefill_tps"),shift("prefill_tps"),
                       side("decode_tps"),shift("decode_tps"),side("ttft_s",3),side("wall_s",3)])
        perf.append([task,p["valid"],p["same_ids"],number(p.get("a_min")),number(p.get("a_max")),number(p.get("a_sd")),
                     number(p.get("b_min")),number(p.get("b_max")),number(p.get("b_sd")),
                     change(p),number(p.get("pct_min"),2),number(p.get("pct_max"),2),number(p.get("pct_sd"),2),
                     number(p.get("AB_pct"),2),number(p.get("BA_pct"),2)])
        latency.append([task,side("p50_ms",3),side("p95_ms",2),side("p99_ms",2),shift("ttft_s"),shift("wall_s")])
        if prompt in ("2k","8k","rust","holdout"):
            memory.append([task,side("peak_dxgi",2,2**-30),side("peak_working_set",2,2**-30),
                           side("resident_pair_fraction_est",2,100),side("prefill_weight_bytes",2,2**-30),
                           side("prefill_ple_wait_s",2,1000)])
            pending.append([task,number(f["proposed"],0),number(f["accepted"],0),number(f["verified_rows"],0),
                            number(f["rounds"],0),number(f["delivered_per_round"],3),
                            side("draft_s",3),side("verify_s",3),side("rollback_s",3)])
    pieces=dict(
        speed=table(["題目","輸入","F 交付","Prefill A／F","配對 Δ","Decode A／F","配對 Δ","TTFT 秒 A／F","Wall 秒 A／F"],timing),
        spread=table(["題目","有效","同 ID","A 最低","A 最高","A σ","F 最低","F 最高","F σ","配對 Δ","最低 %","最高 %","σ 百分點","AF %","FA %"],perf),
        latency=table(["題目","P50 ms A／F","P95 ms A／F","P99 ms A／F","TTFT Δ","Wall Δ"],latency),
        resources=table(["題目","DXGI GiB","工作集 GiB","常駐配對 %","換入 GiB","PLE 等候 ms"],memory),
        mtp=table(["題目","F 提議","F 接納","F 驗證行","F 輪數","F 交付／輪","草稿秒 A／F","驗證秒 A／F","回滾秒 A／F"],pending))
    if component:
        pieces["parts"]=table(["題目","Q5_K","GQA","GDN＋卷積","HC","合併 F"],component)
    return pieces


def info(root,tag):
    rows=read(root/(tag+"-runs.csv"))
    useful=[r for r in rows if r["task"]!="warm"]
    pairs=read(root/(tag+"-pairs.csv"))
    sessions=read(root/(tag+"-sessions.csv"))
    def num(key):
        return [float(r[key]) for r in sessions if r[key]!="N/A"]
    def mid(key):
        return number(median(float(s[key]) for s in sessions),3)
    def span(key):
        return f'{number(min(num(key+"_min")),0)}–{number(max(num(key+"_max")),0)}'
    print(tag,len(sessions),len(useful),"valid",sum(r["status"]=="recorded" for r in useful),
          "holdout",sum(r.get("exact")=="True" for r in useful),
          "pairs",len(pairs),"ids/mtp/answer",*[sum(p[k]=="True" for p in pairs) for k in ("same_ids","same_mtp","same_answer")],
          "ids per task",{k:len({r["tokens_sha256"] for r in useful if r["task"]==k}) for k in ORDER},
          "reused kv",sum(int(r["cached"]) for r in rows))
    print("ready/warm",mid("ready_s"),mid("warmup_s"),"sclk/temperature/power",span("sclk_mhz"),span("temp"),span("power"),
          "duration min",round(sum(num("elapsed"))/60,2))
    print("profile",len({r["profile_id"] for r in useful}),"load/show median",
          *[median(float(r[k]) for r in useful if r[k]!="N/A") for k in ("load_s","show_s")])
    print("settled", [(p["task"],round(float(p["pct_median"]),2),p["direction"])
            for p in read(root/(tag+"-summary.csv")) if p["variant"]=="F" and p["metric"]=="prefill_tps" and p["pct_median"]!="N/A"])


if __name__=="__main__":
    root=Path(sys.argv[1])
    out=Path(sys.argv[2])
    out.mkdir(exist_ok=True,parents=True)
    for tag in ("all","sensitivity","check","q4"):
        if not (root/(tag+"-summary.csv")).is_file():
            continue
        for kind,t in render(root,tag).items():
            (out/(tag+"-"+kind+".md")).write_text(t,encoding="utf8")
        if tag!="sensitivity":
            info(root,tag)
