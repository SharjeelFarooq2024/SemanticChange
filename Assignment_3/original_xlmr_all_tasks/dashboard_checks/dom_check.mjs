import fs from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";
const fixtures=JSON.parse(fs.readFileSync(new URL("./dom_fixtures.json",import.meta.url),"utf8"));
const nodes=[], ids=new Map();
class Element {
 constructor(tag){this.tagName=tag.toUpperCase();this.children=[];this.attrs={};this.dataset={};this.style={};this.className="";this.text="";this.hidden=false;this.listeners={};nodes.push(this);}
 set textContent(v){this.text=String(v);this.children=[];} get textContent(){return this.text+this.children.map(x=>x.textContent).join("");}
 setAttribute(k,v){this.attrs[k]=String(v);if(k==="class")this.className=String(v);if(k==="id"){this.id=String(v);ids.set(String(v),this);}if(k.startsWith("data-"))this.dataset[k.slice(5)]=String(v);}
 getAttribute(k){return this.attrs[k]??null;}
 appendChild(child){if(!(child instanceof Element)){const t=new Element("#text");t.text=String(child);child=t;}this.children.push(child);return child;}
 replaceChildren(...children){this.text="";this.children=[];children.forEach(x=>this.appendChild(x));}
 addEventListener(name,fn){this.listeners[name]=fn;}
 get classList(){const self=this;return{add(c){self.className+=" "+c;},remove(c){self.className=self.className.split(/\s+/).filter(v=>v!==c).join(" ");},toggle(c,on){const has=self.className.split(/\s+/).includes(c);const wanted=on===undefined?!has:on;if(wanted&&!has)this.add(c);if(!wanted&&has)this.remove(c);return wanted;},contains(c){return self.className.split(/\s+/).includes(c);}};}
}
const html=fs.readFileSync("ui/static/index.html","utf8");
for(const match of html.matchAll(/<([a-zA-Z][\w-]*)\b([^>]*)>/g)){
 const e=new Element(match[1]);for(const a of match[2].matchAll(/([\w-]+)="([^"]*)"/g))e.setAttribute(a[1],a[2]);
}
const body=new Element("body"), root=new Element("html");
const document={body,documentElement:root,createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t),createDocumentFragment:()=>new Element("fragment"),createTextNode:v=>{const e=new Element("#text");e.text=String(v);return e;},getElementById:id=>ids.get(id),addEventListener(){},querySelectorAll:s=>nodes.filter(e=>s.startsWith(".")&&e.className.split(/\s+/).includes(s.slice(1)))};
const context=vm.createContext({console,document,window:{location:{hash:""},innerWidth:1440,innerHeight:1050,addEventListener(){},matchMedia(){return{matches:false};}},history:{replaceState(){}},localStorage:{getItem(){return null;},setItem(){}},URLSearchParams,setTimeout,clearTimeout,fetch:async()=>({ok:true,json:async()=>fixtures.word})});
vm.runInContext(fs.readFileSync("ui/static/app.js","utf8"),context);
vm.runInContext(fs.readFileSync("ui/static/tasks.js","utf8"),context);
context.summary=fixtures.summary;context.ablationData=fixtures.ablations;
vm.runInContext("renderTaskCards(summary);state.taskWord='kvinna';",context);
const values=ids.get("three-task-kpis").children.map(card=>card.children[1].textContent);
assert.deepEqual(values,["66.94%","0.4229","76.33%"]);
await vm.runInContext("loadTaskWord('kvinna')",context);
assert.equal(ids.get("sense-distribution-chart").children[0].tagName,"SVG");
assert.equal(ids.get("temporal-change-table").children[0].children[1].children.length,9);
vm.runInContext("renderSenseAblations(ablationData.sense_ablations);renderAblationsTable(ablationData.ablations)",context);
assert.equal(ids.get("sense-ablations-table").children[0].children[1].children.length,6);
assert.equal(ids.get("ablations-table-host").children[0].children[1].children.length,11);
assert.match(ids.get("sense-ablations-note").textContent,/75.63%/);
vm.runInContext("switchTab('tasks')",context);
assert.equal(ids.get("tab-tasks").hidden,false);
assert.equal(ids.get("tab-overview").hidden,true);
vm.runInContext("renderTaskCards({available:false,message:'Results missing',tasks:[]})",context);
assert.match(ids.get("three-task-kpis").textContent,/Results missing/);
assert.equal(ids.get("global-alert").textContent,"");
const result={mode:"DOM contract using real service fixtures; no browser layout engine",task_cards:values,sense_chart_present:true,temporal_rows:9,sense_ablation_rows:6,binary_ablation_rows:11,tab_switch_works:true,missing_results_explicit:true,visual_layout_verified:false};
fs.writeFileSync(new URL("./dom_results.json",import.meta.url),JSON.stringify(result,null,2));
console.log(JSON.stringify(result,null,2));
