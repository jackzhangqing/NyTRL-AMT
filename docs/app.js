"use strict";
const get = id => document.getElementById(id);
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
  zoom.setAttribute("aria-label",link.parentElement.querySelector("h2, h3").textContent);
  zoom.showModal();
}));
large.addEventListener("click",()=>large.classList.toggle("expanded"));
get("close").addEventListener("click",()=>zoom.close());
zoom.addEventListener("click",e=>{if(e.target===zoom)zoom.close();});
