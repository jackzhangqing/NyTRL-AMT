"use strict";
const get = id => document.getElementById(id);
const base = "https://raw.githubusercontent.com/jackzhangqing/NyTRL-AMT/main/data/";
const notes = {
  composite: "The archived composite input combines several disturbances with a field background.",
  square: "Two cycles of a square wave shift the background between two levels. The sharp edges mark the transitions.",
  triangular: "Opposite transients begin at samples 100 and 1,500. Each decays gradually after an abrupt change.",
  impulse: "Three pairs of impulses interrupt the background. The first impulse of each pair is positive."
};
const fieldNotes = {
  train_a_Ex: "Electric component · the two masks differ near the start and end.",
  train_b_Hy: "Magnetic component · both masks select the full excerpt.",
  valid_c_Ey: "Electric component · the demo uses this separate station for validation."
};
function selected(group) {
  return get(group).querySelector('[aria-pressed="true"]').dataset.id;
}
function element(parent, name, attrs, label) {
  const item = document.createElementNS("http://www.w3.org/2000/svg",name);
  for (const [key, val] of Object.entries(attrs)) item.setAttribute(key, val);
  if (label != null) item.textContent = label;
  parent.appendChild(item);
}
function label(svg, x, y, value, fill, anchor="start") {
  element(svg,"text",{x,y,fill,"text-anchor":anchor},value);
}
function chart(svg, h) {
  const w = Math.max(240,Math.floor(svg.clientWidth));
  svg.setAttribute("viewBox","0 0 "+ w +" "+h);
  svg.replaceChildren();
  return w;
}
function grid(svg,w,y1,y2,ticks,stop,ink,line) {
  for (const sec of ticks) {
    const x=w*sec/stop;
    element(svg,"path",{d:"M"+x+" "+y1+"V"+y2,stroke:line,fill:"none"});
    label(svg,x,y2+19,sec===stop ? sec+" s" : sec,ink,
          sec===0?"start":sec===stop?"end":"middle");
  }
}
function synthetic() {
  const id=selected("cases"), svg=get("synth"), example=traces[id];
  const w=chart(svg,281);
  grid(svg,w,21,256,[0,5,10,15,21.33],21.33,"#bdd7df","#2b5261");
  const series=[
    ["Field background",traces.background,"#9ae8d2"],
    ["Injected interference",example.interference,"#ffbf7d"],
    ["Observation",example.observation,"#e8f5ff"]
  ];
  series.forEach(([name,vals,color],row)=>{
    const y=56+85*row, peak=Math.max(...vals.map(Math.abs));
    label(svg,0,y-40,name,color);
    element(svg,"path",{d:"M0 "+y+"H"+w,stroke:"#40616c"});
    const d=vals.map((v,i)=>(i?"L":"M")+(i*w/(vals.length-1)).toFixed(2)+" "+(y-29*v/peak).toFixed(2)).join("");
    element(svg,"path",{d,fill:"none",stroke:color,"stroke-width":1.15});
  });
  get("caseInfo").textContent=notes[id];
  get("caseLink").href=base+"synthetic/"+id+".npz";
  svg.setAttribute("aria-label",id+" interference added to a 3,200-sample field background.");
}
function field() {
  const id=selected("channels"), svg=get("record"), rec=traces[id];
  const w=chart(svg,278);
  const ticks=w<540?[0,64,128,192,256]:[0,32,64,96,128,160,192,224,256];
  grid(svg,w,25,249,ticks,256,"#47616a","#d8e4e3");
  label(svg,0,15,"Observation · recorded amplitude","#133c49");
  const min=Math.min(...rec.low), max=Math.max(...rec.high);
  const y=v=>132-103*(v-min)/(max-min);
  let d="";
  rec.low.forEach((v,i)=>{
    const x=(i+0.5)*w/rec.low.length;
    d+="M"+x.toFixed(2)+" "+y(v).toFixed(2)+"V"+y(rec.high[i]).toFixed(2);
  });
  element(svg,"path",{d,stroke:"#165163","stroke-width":1.05,fill:"none"});
  [["Regenerated mask",rec.mask,"#008479"],["Archived mask",rec.archived,"#bd6720"]].forEach(([name,intervals,fill],i)=>{
    const top=166+55*i;
    label(svg,0,top-8,name,"#243e48");
    element(svg,"rect",{x:0,y:top,width:w,height:21,fill:"#edf2f2"});
    for(const [a,b] of intervals) {
      element(svg,"rect",{x:a*w/38400,y:top,width:(b-a)*w/38400,height:21,fill});
    }
  });
  get("maskInfo").textContent=fieldNotes[id];
  get("maskLink").href=base+"field/"+id+".npz";
  svg.setAttribute("aria-label",fieldNotes[id]);
}
for(const [group,render] of [["cases",synthetic],["channels",field]]){
  const buttons=get(group).querySelectorAll("button");
  buttons.forEach(btn=>btn.addEventListener("click",()=>{
    buttons.forEach(b=>b.setAttribute("aria-pressed",String(b===btn)));
    render();
  }));
  render();
}
window.addEventListener("resize",()=>{synthetic();field();});
get("copy").addEventListener("click",async()=>{
  try {
    await navigator.clipboard.writeText(get("commands").textContent);
    get("copy").textContent="Copied";
  } catch {
    const r=document.createRange();
    r.selectNodeContents(get("commands"));
    const s=window.getSelection();
    s.removeAllRanges();
    s.addRange(r);
    get("copy").textContent="Commands selected";
  }
  setTimeout(()=>get("copy").textContent="Copy commands",2200);
});
const zoom=get("zoom"),large=get("large");
document.querySelectorAll(".plate").forEach(link=>link.addEventListener("click",e=>{
  if(e.ctrlKey||e.metaKey||e.shiftKey||!zoom.showModal) return;
  e.preventDefault();
  large.classList.remove("expanded");
  get("imagefile").href=large.src=link.href;
  large.alt=link.querySelector("img").alt;
  zoom.setAttribute("aria-label",link.parentElement.querySelector("h3").textContent);
  zoom.showModal();
}));
large.addEventListener("click",()=>large.classList.toggle("expanded"));
get("close").addEventListener("click",()=>zoom.close());
zoom.addEventListener("click",e=>{if(e.target===zoom)zoom.close();});
