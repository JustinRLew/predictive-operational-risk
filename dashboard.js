'use strict';
const $=id=>document.getElementById(id);
const put=(id,value)=>{$(id).textContent=value;};
const labels={rule:'Simple rule',logistic:'Logistic regression',xgboost:'XGBoost'};
const percent=n=>n==null?'N/A':(100*n).toFixed(1)+'%';
const sign=n=>(n>0?'+':'')+n.toFixed(2);
const capacity=()=>Number($('k').value);
let data,chosen,selected=0,rankings;
function el(tag,txt='',cls=''){
  const n=document.createElement(tag);n.className=cls;n.textContent=txt;return n;
}
function table(id,headers,records){
  const t=el('table');
  const head=t.createTHead().insertRow();
  headers.forEach(h=>head.append(el('th',h)));
  const body=t.createTBody();
  records.forEach(row=>{
    const tr=body.insertRow();
    row.forEach(v=>tr.append(el('td',v)));
  });
  $(id).replaceChildren(t);
}
function track(width,cls){
  const box=el('div','','track'),fill=el('div','',cls);
  fill.style.width=width+'%';box.append(fill);return box;
}
function rank(){
  rankings=data.traces.map(r=>({...r}));
  for(const model of Object.keys(labels)){
    for(const month of new Set(rankings.map(r=>r.forecast))){
      const group=rankings.filter(r=>r.forecast===month);
      group.sort((a,b)=>b[model]-a[model]||a.control.localeCompare(b.control));
      group.forEach((r,i)=>r[model+'Rank']=i+1);
    }
  }
}
function subset(){
  const k=capacity();
  const filter=$('subset').selectedIndex;
  const records=rankings.filter(r=>{
    const a=r[chosen+'Rank']<=k,b=r.ruleRank<=k;
    return [r.target&&a&&!b,r.target&&b&&!a,r.target&&!a&&!b,!r.target&&a][filter];
  });
  put('count',records.length+' control-months · rank 1 receives first priority. The cutoff is '+k+'.');
  table('examples',['Month','Control','Domain','Rule rank','Model rank','Estimate','Observed'],
    records.map(r=>[r.forecast,r.control,r.domain,r.ruleRank,r[chosen+'Rank'],percent(r[chosen]),r.target?'Failure':'No failure']));
}
function render(){
  const k=capacity();
  put('budget',k+' of 100 controls');
  const total=rankings.filter(r=>r.target).length;
  const count=model=>rankings.filter(r=>r[model+'Rank']<=k&&r.target).length;
  const captured=count(chosen),reviewed=12*k;
  const modelOnly=rankings.filter(r=>r.target&&r[chosen+'Rank']<=k&&r.ruleRank>k).length;
  const ruleOnly=rankings.filter(r=>r.target&&r[chosen+'Rank']>k&&r.ruleRank<=k).length;
  $('stats').replaceChildren();
  for(const [name,value] of [['Reviews over 12 months',reviewed],['Failures identified',captured+' / '+total],
     ['Missed failures',total-captured],['False alarms',reviewed-captured]]){
    const card=el('div',name);
    card.append(el('strong',value));$('stats').append(card);
  }
  put('comparison',labels[chosen]+' is the ML candidate. Its precision is '+percent(captured/reviewed)+
     ' and its recall is '+percent(captured/total)+'.');
  $('bars').replaceChildren();
  for(const [id,label] of Object.entries(labels)){
    const hits=count(id),row=el('div','','bar');
    row.append(el('strong',label),track(100*hits/total,id),el('b',hits+' · '+percent(hits/total)));
    $('bars').append(row);
  }
  const difference=captured-count('rule');
  put('insight',(difference===0?'Same total, different selections. ':labels[chosen]+' finds '+Math.abs(difference)+
    (difference>0?' more':' fewer')+' failures than the rule. ')+
    'The model alone catches '+modelOnly+' failures. The rule alone catches '+ruleOnly+'.');
  subset();queue();
}
function queue(){
  const q=data.queue.slice(0,capacity());
  if(selected>=q.length)selected=0;
  put('chosen',labels[chosen]);
  put('forecastNote','January 2026 simulation · '+q.length+' highest estimates after refitting through December 2025. Outcomes are unknown. Anomaly flags do not change the ranking.');
  $('ranked').replaceChildren();
  q.forEach((r,i)=>{
    const button=el('button','','entry');
    button.append(el('strong',(i+1)+'. '+r.control),el('span',r.domain),el('b',percent(r.probability)));
    button.onclick=()=>{selected=i;explain();if(innerWidth<=800)$('why').scrollIntoView();};
    $('ranked').append(button);
  });
  explain();
}
function explain(){
  const r=data.queue[selected];
  document.querySelectorAll('.entry').forEach((n,i)=>n.setAttribute('aria-pressed',i===selected));
  $('why').replaceChildren(el('h2',r.control+' · '+percent(r.probability)+' estimated risk'),
    el('p',r.domain+' · '+(r.anomaly?'Unusual profile flagged':'No anomaly flag')));
  const largest=Math.max(...r.effects.map(Math.abs),.001);
  $('drivers').replaceChildren();
  const order=r.effects.map((v,i)=>({v,i})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v));
  for(const {v,i} of order){
    const line=el('div','','trackTitle'),cls=v>=0?'positive':'negative';
    line.append(el('span',data.features[i]+' · '+r.values[i]),el('strong',sign(v),cls));
    $('drivers').append(line,track(100*Math.abs(v)/largest,cls));
  }
  put('basis','Contributions are in log-odds relative to a base of '+sign(data.bias)+
      '. Positive values raise the score. Bar lengths show relative magnitude within this control. These associations do not establish cause.');
}
function monitoring(){
  table('quality',['Method','ROC AUC','Average precision','Brier loss'],
    Object.entries(data.holdout).map(([k,m])=>[labels[k],m.auc.toFixed(3),m.ap.toFixed(3),m.brier?.toFixed(3)??'—']));
  for(const d of data.drift){
    const line=el('div','','line');
    line.append(el('span',d.name),el('strong',sign(d.shift)+(d.flag?' · Check':''),d.flag?'negative':''));
    $('drift').append(line);
  }
  put('calText',labels[chosen]+' · Average estimate versus observed failure frequency by risk band.');
  table('cal',['Records','Mean estimate','Observed'],data.calibration.map(c=>[c.count,percent(c.expected),percent(c.actual)]));
}
function tab(name){
  for(const [id,section] of [['test','backtest'],['queue','forecast'],['monitor','health']]){
    $(id).setAttribute('aria-pressed',id===name);
    $(section).hidden=id!==name;
  }
  $('capacity').hidden=name==='monitor';
}
async function start(){
  const result=await fetch('./report.json');
  if(!result.ok)throw Error('Missing report');
  data=await result.json();chosen=data.chosen;
  rank();monitoring();render();tab('test');
  for(const id of ['test','queue','monitor'])$(id).onclick=()=>tab(id);
  $('k').oninput=render;
  $('reset').onclick=()=>{$('k').value=data.capacity;render();};
  $('subset').onchange=subset;
  $('export').onclick=()=>{
    const records=data.queue.slice(0,capacity()).map((r,i)=>[i+1,r.control,r.domain,r.probability,r.anomaly]);
    const csv=['rank,control,domain,probability,anomaly',...records.map(r=>r.join(','))].join('\n');
    const a=el('a');
    a.download='January-2026-review-queue.csv';
    a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),2000);
  };
}
start().catch(()=>put('error','Unable to load the backtest. Serve the dashboard with its generated report.json.'));
