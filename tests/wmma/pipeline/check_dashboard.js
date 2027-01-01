// Offline regression check for every view. A small DOM adapter also works on
// a CI worker with Node and no installed browser. No external requests.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const page = fs.readFileSync(process.argv[2], "utf8");
const source = page.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes = {};
class Node {
    constructor() { this.items=[]; this.value=""; }
    replaceChildren(...items) {
        this.items=items;
        this.value=items.length ? items[0].value : "";
    }
    append(item) {this.items.push(item)}
    querySelector(q) {
        if (q==="button") return this.button ||= new Node();
        if(q===".picked button") return this.items.find(x=>x.className==="picked").button;
        throw Error("unexpected lookup "+q);
    }
    focus() {}
}
const context=vm.createContext({
    Option: class { constructor(label,value) {this.label=label; this.value=value} },
    document: {
        getElementById(id) { assert.ok(page.includes('id="'+id+'"'));return nodes[id] ||= new Node() },
        createElement(type) { assert.equal(type,"tr");return new Node() }
    }
});
vm.runInContext(source,context,{timeout:3000});
let details=0;
for (const batch of nodes.set.items) {
    nodes.set.value=batch.value;
    nodes.set.onchange();
    const expected=batch.value==="all"?6:4;
    const arms=batch.value==="all"||batch.value==="sensitivity"?5:1;
    assert.equal(nodes.arm.items.length,arms);
    for (const choice of nodes.arm.items) {
        nodes.arm.value=choice.value;
        nodes.arm.onchange();
        for (const metric of nodes.metric.items) {
            nodes.metric.value=metric.value;
            nodes.metric.onchange();
            assert.equal(nodes.rows.items.length,7);
            for (let i=0;i<7;++i) {
                nodes.rows.items[i].button.onclick();
                assert.equal(nodes.rows.items[i].className,"picked");
                assert.equal((nodes.samples.innerHTML.match(/<tr>/g)||[]).length,expected);
                assert.doesNotMatch(nodes.samples.innerHTML+" "+nodes.rows.items[i].innerHTML,/NaN|undefined|Infinity/);
                details++;
            }
        }
    }
}
assert.ok(details>0);
console.log(nodes.set.items.length,"batches,",details,"detail views verified");
