(function(){'use strict';document.documentElement.classList.add('js');
var reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
var fine=window.matchMedia('(hover: hover) and (pointer: fine)').matches;
// scroll reveal
var els=document.querySelectorAll('.reveal');
if('IntersectionObserver' in window&&!reduced){var io=new IntersectionObserver(function(es){es.forEach(function(e){if(e.isIntersecting){e.target.classList.add('in');io.unobserve(e.target);}});},{threshold:.08,rootMargin:'0px 0px -4% 0px'});els.forEach(function(el){io.observe(el);});}
else{els.forEach(function(el){el.classList.add('in');});}
// 3D tilt cards (fine pointers only)
if(fine&&!reduced){document.querySelectorAll('[data-tilt]').forEach(function(card){var raf=null;
card.addEventListener('pointermove',function(ev){if(raf)return;raf=requestAnimationFrame(function(){raf=null;var r=card.getBoundingClientRect();var x=(ev.clientX-r.left)/r.width-.5,y=(ev.clientY-r.top)/r.height-.5;card.style.transform='rotateY('+(x*7).toFixed(2)+'deg) rotateX('+(-y*7).toFixed(2)+'deg) translateY(-4px)';});});
card.addEventListener('pointerleave',function(){card.style.transform='';});});}
// layered hero parallax (mouse + gentle scroll)
var hero=document.querySelector('.hero3d');
if(hero&&!reduced){var layers=hero.querySelectorAll('[data-depth]');var ticking=false;
function apply(mx,my){layers.forEach(function(l){var d=parseFloat(l.getAttribute('data-depth'))||0;l.style.transform='translate3d('+(mx*d)+'px,'+(my*d)+'px,0)';});}
if(fine){hero.addEventListener('pointermove',function(ev){var r=hero.getBoundingClientRect();apply(((ev.clientX-r.left)/r.width-.5)*-22,((ev.clientY-r.top)/r.height-.5)*-14);});hero.addEventListener('pointerleave',function(){apply(0,0);});}
window.addEventListener('scroll',function(){if(ticking)return;ticking=true;requestAnimationFrame(function(){ticking=false;var r=hero.getBoundingClientRect();if(r.bottom>0&&r.top<innerHeight){var p=Math.max(-1,Math.min(1,-r.top/Math.max(1,r.height)));layers.forEach(function(l){var d=parseFloat(l.getAttribute('data-depth'))||0;l.style.transform='translate3d(0,'+(p*d*1.6)+'px,0)';});}});},{passive:true});}
// evidence / fact-status filter
document.querySelectorAll('.evidence').forEach(function(panel){var btns=panel.querySelectorAll('button[data-filter]');
btns.forEach(function(btn){btn.addEventListener('click',function(){btns.forEach(function(b){b.setAttribute('aria-pressed','false');});btn.setAttribute('aria-pressed','true');
var f=btn.getAttribute('data-filter');document.querySelectorAll('.factbox li').forEach(function(li){var t=li.textContent.toLowerCase();
if(f==='all'){li.classList.remove('dim','hit');}
else if(t.indexOf(f)>-1){li.classList.add('hit');li.classList.remove('dim');}
else{li.classList.add('dim');li.classList.remove('hit');}});});});});
// V2 reading progress (accent bar)
var prog=document.getElementById('progress');
if(prog){var pTick=false;window.addEventListener('scroll',function(){if(pTick)return;pTick=true;requestAnimationFrame(function(){pTick=false;var h=document.documentElement;var max=h.scrollHeight-innerHeight;prog.style.width=(max>0?(h.scrollTop/max*100):0)+'%';});},{passive:true});}
// V2 story-hero parallax
var sh=document.querySelector('.story-hero .bg img');
if(sh&&!reduced){var sTick=false;window.addEventListener('scroll',function(){if(sTick)return;sTick=true;requestAnimationFrame(function(){sTick=false;var y=Math.min(scrollY,900);sh.style.transform='translateY('+(y*.22)+'px) scale(1.06)';});},{passive:true});}
// V2 atmosphere canvas: snow|fog|embers|stars|rain|flicker|waves
var effect=document.body.getAttribute('data-effect')||'none';
var fxCol=document.body.getAttribute('data-fx')||'232,225,208';
var canvas=document.getElementById('fx-canvas'),toggle=document.getElementById('fx-toggle');
var running=false,rafId=null,parts=[],W=0,H=0,ctx=canvas?canvas.getContext('2d'):null,t0=0;
function sizeFx(){if(!canvas)return;W=canvas.width=innerWidth;H=canvas.height=innerHeight;}
function seed(){parts=[];var n=Math.round(Math.min(160,Math.max(36,innerWidth/9)));if(effect==='fog')n=Math.round(n/7);if(effect==='flicker')n=0;if(effect==='waves')n=5;
for(var i=0;i<n;i++)parts.push({x:Math.random()*W,y:Math.random()*H,r:.6+Math.random()*2.4,s:.25+Math.random()*.9,ph:Math.random()*6.28,drift:(Math.random()-.5)*.5});}
function draw(ts){if(!running)return;var t=(ts-t0)/1000;ctx.clearRect(0,0,W,H);
if(effect==='flicker'){var a=.16+Math.abs(Math.sin(t*7)+Math.sin(t*13.7))*.10;if(Math.random()<.012)a=.5;var g=ctx.createRadialGradient(W/2,H/2,Math.min(W,H)*.32,W/2,H/2,Math.max(W,H)*.72);g.addColorStop(0,'rgba(0,0,0,0)');g.addColorStop(1,'rgba(0,0,0,'+a.toFixed(3)+')');ctx.fillStyle=g;ctx.fillRect(0,0,W,H);}
else if(effect==='waves'){for(var w=0;w<parts.length;w++){ctx.beginPath();var base=H*.62+w*H*.085;for(var x=0;x<=W;x+=14){var y=base+Math.sin(x/190+t*.7+w*1.3)*16+Math.sin(x/67-t*.4)*5;x===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}ctx.strokeStyle='rgba('+fxCol+','+(0.20-w*.03)+')';ctx.lineWidth=22-w*3;ctx.stroke();}}
else{parts.forEach(function(p){
 if(effect==='snow'){p.y+=p.s*1.1;p.x+=Math.sin(t+p.ph)*.6+p.drift;ctx.fillStyle='rgba('+fxCol+',.85)';ctx.beginPath();ctx.arc(p.x,p.y,p.r,0,6.29);ctx.fill();}
 else if(effect==='embers'){p.y-=p.s*1.3;p.x+=Math.sin(t*2+p.ph)*.8;var tw=.45+Math.abs(Math.sin(t*3+p.ph))*.55;ctx.fillStyle='rgba('+fxCol+','+tw.toFixed(2)+')';ctx.shadowColor='rgba('+fxCol+',.9)';ctx.shadowBlur=8;ctx.beginPath();ctx.arc(p.x,p.y,p.r*.8,0,6.29);ctx.fill();ctx.shadowBlur=0;}
 else if(effect==='stars'){var tw2=.25+Math.abs(Math.sin(t*1.4+p.ph))*.75;ctx.fillStyle='rgba('+fxCol+','+tw2.toFixed(2)+')';ctx.beginPath();ctx.arc(p.x,p.y,p.r*.75,0,6.29);ctx.fill();}
 else if(effect==='rain'){p.y+=9+p.s*8;p.x+=1.6;ctx.strokeStyle='rgba('+fxCol+',.4)';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(p.x-3,p.y+15+p.s*10);ctx.stroke();}
 else if(effect==='fog'){p.x+=p.drift*.7;var fg=ctx.createRadialGradient(p.x,p.y,0,p.x,p.y,150+p.r*70);fg.addColorStop(0,'rgba('+fxCol+',.075)');fg.addColorStop(1,'rgba('+fxCol+',0)');ctx.fillStyle=fg;ctx.beginPath();ctx.arc(p.x,p.y,150+p.r*70,0,6.29);ctx.fill();}
 if(p.y>H+24){p.y=-24;p.x=Math.random()*W;}if(p.y<-24){p.y=H+24;p.x=Math.random()*W;}
 if(p.x>W+260)p.x=-260;if(p.x<-260)p.x=W+260;});}
rafId=requestAnimationFrame(draw);}
function startFx(){if(!canvas||effect==='none'||reduced||running)return;sizeFx();seed();running=true;t0=performance.now();rafId=requestAnimationFrame(draw);if(toggle)toggle.setAttribute('aria-pressed','true');}
function stopFx(){running=false;if(rafId)cancelAnimationFrame(rafId);if(ctx)ctx.clearRect(0,0,W,H);if(toggle)toggle.setAttribute('aria-pressed','false');}
if(toggle){if(effect==='none'||reduced){toggle.hidden=true;}else{toggle.addEventListener('click',function(){running?stopFx():startFx();});}}
document.addEventListener('visibilitychange',function(){if(document.hidden){if(running){stopFx();toggle&&toggle.setAttribute('data-resume','1');}}else if(toggle&&toggle.getAttribute('data-resume')==='1'){toggle.removeAttribute('data-resume');startFx();}});
var rz;window.addEventListener('resize',function(){clearTimeout(rz);rz=setTimeout(function(){if(running){sizeFx();seed();}},200);});
startFx();
})();