"""Build an offline, filterable cross-engine dashboard from the published CSVs."""
import csv
import json
from pathlib import Path
import sys

LAYOUT = r"""<!DOCTYPE html>
<html lang="zh-HK">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spud 同 Strata 實測 ｜ RX 9070 XT</title>
<style>
:root{--ink:#0c2939;--dim:#496071;--paper:#f4f6f8;--a:#355aa7;--b:#087463;--line:#dce2ea;--light:#f0f4fb}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.5 'Segoe UI','Microsoft JhengHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1250px;padding:28px 24px 56px;margin:auto}
header{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:5px 20px}
.eyebrow{color:var(--b);font-size:13px;letter-spacing:1px;font-weight:700}
h1{font-size:clamp(26px,4vw,40px);margin:6px 0 4px;letter-spacing:-.8px}h2{font-size:21px;margin:0}p,small{color:var(--dim)}p{margin:8px 0 14px}a{color:#234a8b;text-underline-offset:4px}
a:hover{color:var(--b)}nav{display:flex;flex-wrap:wrap;gap:8px 17px;font-size:14px}
.filters{display:flex;flex-wrap:wrap;gap:10px 15px;margin:22px 0 12px;align-items:end}
label{display:grid;gap:4px;color:var(--dim);font-size:13px;font-weight:600}
select{appearance:auto;cursor:pointer;font:500 15px 'Segoe UI','Microsoft JhengHei',sans-serif;border:1px solid #b0bfcb;border-radius:8px;background:#fff;color:var(--ink);padding:9px 13px}
:focus-visible{outline:3px solid #d3871e;outline-offset:3px}
.box{background:white;border:1px solid var(--line);padding:22px 22px 16px;border-radius:15px;margin:14px 0}
.flex{display:flex;align-items:center;gap:8px 18px;flex-wrap:wrap;justify-content:space-between}
.scroll{overflow-x:auto;margin:10px -8px 0;padding:0 8px}
table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap;font-size:14px}
th{color:var(--dim);background:#f4f7fa;font-size:13px}th,td{padding:11px 9px;border-bottom:1px solid var(--line)}
tr:last-child td{border-bottom:none}th:first-child,td:first-child{text-align:left;position:sticky;left:0}
td:first-child{background:white;font-weight:600}tbody tr:hover td{background:#eff4fa}
.aa{color:var(--a)}.bb{color:var(--b)}.aa,.bb{font-weight:700}
.aa i,.bb i{display:inline-block;width:11px;height:11px;background:currentColor;margin-right:6px;border-radius:2px}.bar{min-width:120px;display:grid;gap:4px}.bar span{height:8px;border-radius:0 3px 3px 0;background:var(--a)}.bar span+span{background:var(--b)}
.weak{color:#697783;font-size:13px}.small{font-size:14px}.warn{border-left:3px solid #cc8c33;padding:6px 14px;background:#fffbef;border-radius:0 8px 8px 0;color:#6b4b12}
summary{cursor:pointer;font-weight:600}summary:hover{color:var(--b)}
@media(max-width:690px){main{padding:16px 12px 36px}.box{padding:14px 12px}th,td{padding:9px 6px}.filters{gap:8px}select{font-size:14px;padding:8px}}
</style>
<main>
<div class="eyebrow">RX 9070 XT　 /　16 GiB　 /　GFX1201　 /　30 DEC 2026</div>
<header><h1>Spud 同 Strata 速度對照</h1>
<nav><a href="../../rdna4-strata.md">研究報告</a><a href="summary.csv">統計</a><a href="pairs.csv">配對</a><a href="runs.csv">逐次</a><a href="sessions.csv">冷啟動</a><a href="exclusions.csv">排除紀錄</a><a href="excluded-pairs.csv">原輪差值</a><a href="startup-guards.csv">啟動保護</a></nav></header>
<p>Spud 使用固定實驗配置。Strata 按 v0.2.44 配套嘅公開參數重播。兩邊使用相同請求、262,144 context，量度前已預熱。只計零快取。</p>
<section class="box">
<div class="flex"><h2>Strata Auto → Spud 固定配置</h2>
<label>輸入<select id="scope"></select></label></div>
<div class="scroll" id="overview"></div>
<p class="small">兩邊各交付 128 枚。箭嘴左邊係 Strata，右邊係 Spud。時間縮短用負數表示。星號代表未能分辨。下方可改用顯式 DFlash-2 或關閉推測嘅數據。</p>
</section>
<div class="filters">
<label>模型<select id="model"></select></label>
<label>Strata 配置<select id="mode"></select></label>
<label>指標<select id="metric"></select></label>
</div>
<div class="box">
<div class="flex"><h2 id="title"></h2><div class="small"><span class="aa"><i></i>Strata</span>　　 <span class="bb"><i></i>Spud</span></div></div>
<p id="note" class="small"></p>
<div class="scroll" id="summary"></div>
<p class="small">每列兩條色帶用同一尺度，最長一條代表該列較大嘅值。變化按每對 Spud / Strata − 1 計，再取中位數。吞吐量愈高愈好，時間愈低愈好。</p>
<div class="warn small" id="alert"></div>
</div>
<details class="box" open><summary>逐對時間、速度同交付長度</summary><div class="scroll" id="pairs"></div></details>
<details class="box"><summary>推測模式同驗證證據</summary><div class="scroll" id="modes"></div><p class="small">計數定義隨引擎改變。Strata 嘅 suffix 同草稿可以同時工作。零計數無法證明曾經驗證草稿。</p></details>
<details class="box"><summary>判讀方式</summary>
<p class="small">AB 先 Strata 後 Spud，BA 相反。四對都有效、方向一致、配對差幅中位數至少 3% 並大過雙方嘅變異系數，先列出明顯優勢。長題只量一對。輸出數唔同嘅 wall 只反映該次工作。單一 Spud 請求可以同多款 Strata 模式比較，唔重複計樣本。</p>
<p class="small">Decode 用交付數減一除以首枚至末枚交付時間。TTFT 由送出請求至首枚有效輸出。P50、P95 同 P99 係逐枚交付間隔。多枚一齊送達時，中位間隔可以接近零。Spud 經 SSE，Strata 用公開 stdio。所有模式都保留草稿、驗證同回滾耗時。</p></details>
</main>
<script>
const data=__DATA__
const $=id=>document.getElementById(id)
const models={muse:'Muse IQ3_XXS',nano:'Nano IQ2_S',iq3s:'Qwen4 UD-IQ3_S',q4:'Qwen4 UD-Q4_K_XL'}
const modes={auto:'Auto',dflash:'DFlash-2',off:'推測 OFF'}
const names={story:'寫作',math:'數學',code:'多檔編程','2k':'2K','8k':'8K',inventory:'庫存',rust:'Rust 全文',holdout:'獨立長文'}
const metrics={prefill_tps:'Prefill · tok/s',decode_tps:'Decode · tok/s',ttft_s:'TTFT · 秒',wall_s:'Wall · 秒',p50_ms:'P50 · ms',p95_ms:'P95 · ms',p99_ms:'P99 · ms'}
const sp={muse:'S3 · OFF',nano:'S4 · N-gram · 11,600 MiB',iq3s:'P3 · MTP-2',q4:'P3 · MTP-2'}
const label={spud:'Spud',strata:'Strata',mixed:'方向不一',noise:'未能分辨',insufficient:'不足四對',order:'次序不齊'}
const verification={'nonzero counters':'有計數','off':'關閉','unconfirmed':'未確認','loaded; no verification counters':'已載入，零計數','fallback':'回退'}
const fmt=(s,n=2)=>s==null||s==='N/A'?'N/A':Number(s).toLocaleString('zh-HK',{minimumFractionDigits:n,maximumFractionDigits:n})
const percent=s=>s==null||s==='N/A'?'N/A':(Number(s)>0?'+':'')+fmt(s)+'%'
function options(id,items){
 const el=$(id)
 el.replaceChildren(...Object.entries(items).map(([key,name])=>new Option(name,key)))
}
function table(id,headers,rows){
 const t=document.createElement('table'),head=t.createTHead().insertRow(),body=t.createTBody()
 for(const h of headers){let cell=document.createElement('th');cell.textContent=h;head.append(cell)}
 for(const r of rows){const line=body.insertRow();for(const v of r){let c=line.insertCell();if(v instanceof Node)c.append(v);else c.textContent=v}}
 $(id).replaceChildren(t)
}
function bars(a,b){
 let q=document.createElement('div');q.className='bar'
 if(!(+a>=0&&+b>=0))return q
 for(let n of [+a,+b]){let s=document.createElement('span');s.style.width=100*n/(Math.max(+a,+b)||1)+'%';q.append(s)}
 return q
}
function tag(k){let el=document.createElement('span');el.className=k==='spud'?'bb':k==='strata'?'aa':'weak';el.textContent=label[k];return el}
function overview(){
 const scope=$('scope').value
 const a=data.summary.filter(v=>v.opponent==='auto'&&v.task===scope)
 const body=[]
 for(const [id,name] of Object.entries(models)){
  const m=Object.fromEntries(a.filter(v=>v.model_key===id).map(v=>[v.metric,v]))
  if(!m.wall_s)continue
  const two=(v,n)=>fmt(v.strata_median,n)+' → '+fmt(v.spud_median,n)+(['spud','strata'].includes(v.verdict)?'':' *')
  body.push([name,fmt(m.wall_s.prompt,0),m.wall_s.n,two(m.prefill_tps,1),two(m.decode_tps,1),two(m.ttft_s,2),two(m.wall_s,2),percent(m.wall_s.pct_median),tag(m.wall_s.verdict)])
 }
 table('overview',['模型','實際輸入','有效對','Prefill tok/s','Decode tok/s','TTFT 秒','Wall 秒','Wall 變化','Wall 較短'],body)
}
function update(){
 const id=$('model').value,s=$('mode').value,k=$('metric').value
 const filter=v=>v.model_key===id&&v.opponent===s
 const stats=data.summary.filter(v=>filter(v)&&v.metric===k)
 const seq=data.pairs.filter(filter)
 const order=t=>Object.keys(names).indexOf(t.task)
 const sorted=seq.sort((a,b)=>order(a)-order(b)||a.pair-b.pair)
 $('title').textContent=metrics[k]+(k.endsWith('tps')?'　↑':'　↓')
 $('note').textContent='Spud '+sp[id]+'　｜　Strata '+modes[s]+'　｜　'+(k.endsWith('tps')?'愈高愈好':'愈低愈好')
 $('alert').textContent=({nano:'Strata Auto 使用 DMTP-5。抽樣同 greedy 要分開核對推測計數。Spud 固定配置降低咗顯存預算，唔代表原本 Auto。',muse:'Spud 關閉推測解碼。Strata Auto 用 INT4-Q4_K 草稿同 suffix，明確 DFlash-2 關閉 suffix。OFF 最適合對照兩邊嘅普通生成。',iq3s:'兩個引擎用同一版本嘅 Unsloth v3.5 原始權重，打包、常駐量同推測設定有別。',q4:'兩個引擎用同一版本嘅 Unsloth v3.5 原始權重，打包、常駐量同推測設定有別。'})[id]
 if((id==='iq3s'||id==='q4')&&s==='auto')$('alert').textContent+=' 今輪 Auto 已載入 Q8 MTP，worker 另有無法開啟 draft_vocab.bin 嘅警告。'
 if(id==='q4'&&seq.some(p=>p.valid!=='True'))$('alert').textContent+=' 有啟動保護改動批量同專家數。失配嘅速度保留喺下表，唔入中位數。'
 if(id==='nano')$('alert').textContent+=' 長文分派核對嘅額外短題唔計入量度。'
 const precision=k==='ttft_s'||k.endsWith('_ms')?3:2
 table('summary',['工作','輸入','有效對','Strata 中位','Spud 中位','相對大小','配對變化','最小至最大','判讀'],stats.sort((a,b)=>order(a)-order(b)).map(v=>[
  names[v.task],fmt(v.prompt,0),v.n,fmt(v.strata_median,precision),fmt(v.spud_median,precision),bars(v.strata_median,v.spud_median),percent(v.pct_median),percent(v.pct_low)+' 至 '+percent(v.pct_high),tag(v.verdict)]))
 const two=(p,f,n=2)=>fmt(p[f+'_strata'],n)+' / '+fmt(p[f+'_spud'],n)
 table('pairs',['工作','輪次','Strata / Spud 交付','Prefill','Decode','TTFT 秒','Wall 秒','ID','狀態'],sorted.map(p=>[
  names[p.task],p.pair+' · '+p.order,two(p,'delivered',0),two(p,'prefill_tps'),two(p,'decode_tps'),two(p,'ttft_s',3),two(p,'wall_s'),p.same_ids==='True'?'相同':'不同',p.valid==='True'?'有效':'排除']))
 table('modes',['工作','輪次','Strata 模式','Strata 紀錄','提議 / 接納','Spud 模式','Spud 紀錄','提議 / 接納'],sorted.map(p=>[
 names[p.task],p.pair,p.mode_strata,verification[p.verified_strata]||p.verified_strata,p.proposed_strata+' / '+p.accepted_strata,p.mode_spud,verification[p.verified_spud]||p.verified_spud,p.proposed_spud+' / '+p.accepted_spud]))
}
function reset(){
 const current=$('mode').value
 const available=Object.fromEntries(Object.entries(modes).filter(([s])=>data.pairs.some(p=>p.model_key===$('model').value&&s===p.opponent)))
 options('mode',available)
 if(available[current])$('mode').value=current
 update()
}
options('model',Object.fromEntries(Object.entries(models).filter(([m])=>data.pairs.some(p=>m===p.model_key))))
options('metric',metrics)
options('scope',{'8k':'8K','2k':'2K',story:names.story,math:names.math,code:names.code})
$('scope').onchange=overview
overview()
$('model').onchange=reset;$('mode').onchange=$('metric').onchange=update
reset()
</script>
</html>"""


def page(folder):
    data={}
    for name in ("pairs","summary"):
        with (folder/(name+".csv")).open(encoding="utf8",newline="") as fp:
            data[name]=list(csv.DictReader(fp))
    # All displayed cells use textContent. Prevent closing the script early.
    payload=json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    (folder/"index.html").write_text(LAYOUT.replace("__DATA__",payload),encoding="utf8")


if __name__=="__main__":
    page(Path(sys.argv[1]))
