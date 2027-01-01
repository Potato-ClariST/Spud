// Exercise the embedded app with no browser or network dependency.
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const page=fs.readFileSync(process.argv[2],"utf8");
assert(!page.includes("/*DATA*/null"));
const source=page.split("<script>")[1].split("</script>")[0];
const nodes=new Map();
const get=id=>{
    if(!nodes.has(id))nodes.set(id,{dataset:{tab:id,task:id},setAttribute(){},classList:{add(){}}});
    return nodes.get(id)
};
const doc={getElementById:get,querySelectorAll:s=>{
    const a=(s==='nav button'?['app','gpu','quality','repair','direct']:s==='[data-task]'?['story','math','code','2k','8k','rust','holdout']:['column']).map(get);
    a.item=i=>a[i];return a;
}};
const ctx=vm.createContext({document:doc});
vm.runInContext(source,ctx);
const run=s=>vm.runInContext(s,ctx);
const see=word=>{const h=get('view').innerHTML;assert(h.includes(word),word);assert(!/NaN|undefined|Infinity/.test(h))};
const set=(k,value)=>get(k).onchange({target:{value}});
get("direct").onclick();see('IQ3_XXS');
for(const key of ['iq_rows','iq_final','iq_alt','input_fast','input_alt','input_extra']){
    set('directMode',key);
    for(const cost of ['complete','prepacked']){set('cost',cost);see('8,192')}
}
if(!run("d.preview")){
    set('directMode','linked');see('最終連結模組');
    assert.equal(run("d.direct.length"),189);
    if(run("d.fullTrace.length")){
        assert.equal(run("d.fullTrace.length"),9);
        see("計時外重播");
    }
    for(const test of ["AB","AC","BC"]){
        set("test",test);
        for(const metric of ["prefill_tps","decode_tps","ttft_s","wall_s","p50_ms","p95_ms","p99_ms"]){
            set("dm",metric);see("開發 474");
        }
    }
}
get("repair").onclick();
if(run("d.fixes.length")){
    for(const key of ["AB","AC","BC"]){
        set("contrast",key);
        for(const k of ["prefill_tps","decode_tps","ttft_s","wall_s","p50_ms","p95_ms","p99_ms"]){
            set("rm",k);see("IQ3_S");
            if(run('d.fixes.some(x=>x.group==="gs")')){
                set('weight','gs');see("4,959");see('/ 4');
                set('weight','fixed');see("3,200");see('/ 6');
            }
        }
    }
    set("split","repeat");see("IQ3_XXS");
}
get("app").onclick();see('Prefill');
for(const v of ["full","iq3s","tail","last"]){
    set('variant',v);
    for(const m of run("Object.keys(metrics)")){
        set('metric',m);
        see('每對實測');
    }
}
get("holdout").onclick(); see("獨立長文 · 每對實測");
get("gpu").onclick();see("IQ3_S");
for(const k of ["iq_lut","iq_wide","header"]){set("mode",k);see("IQ3_XXS")}
get("quality").onclick();see('路由');
if(!run("d.preview")){
    assert.equal(run("d.runs.length"),210);
    assert.equal(run("d.pairs.length"),168);
    assert.equal(run("d.teacher.length"),7);
    assert.equal(run("d.fixes.length"),294);
    see('PPL');
}
get('app').onclick();see('每對實測');
console.log("Checked all tabs, metrics and variants.");
