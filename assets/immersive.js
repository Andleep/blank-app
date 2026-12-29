(function(){'use strict';
var reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
var audioType=document.body.getAttribute('data-audio')||'';
/* effects toggle persistence (sync with app.js canvas toggle) */
var fxBtn=document.getElementById('fx-toggle');
function applyFx(on){document.body.classList.toggle('fx-off',!on);try{localStorage.setItem('vl-fx',on?'1':'0')}catch(e){}}
try{if(localStorage.getItem('vl-fx')==='0'){applyFx(false);if(fxBtn&&fxBtn.getAttribute('aria-pressed')==='true')fxBtn.click();}}catch(e){}
if(fxBtn)fxBtn.addEventListener('click',function(){setTimeout(function(){applyFx(fxBtn.getAttribute('aria-pressed')==='true')},0);});
if(reduced)document.body.classList.add('fx-off');
/* depth meter + vignette closes with progress + scene parallax */
var depthPct=document.getElementById('depth-pct'),vig=document.getElementById('vignette'),tick=false;
var sceneFigs=document.querySelectorAll('figure.scene.blend');
addEventListener('scroll',function(){if(tick)return;tick=true;requestAnimationFrame(function(){tick=false;
var h=document.documentElement,max=h.scrollHeight-innerHeight,p=max>0?h.scrollTop/max:0;
if(depthPct)depthPct.textContent=Math.round(p*100)+'%';
if(vig&&!document.body.classList.contains('heartbeat')&&!vig.classList.contains('pulse'))vig.style.opacity=(0.22+p*0.5).toFixed(2);
var bd=document.querySelector('.blend-backdrop img');if(bd)bd.style.transform='translateY('+(p*-60)+'px) scale(1.08)';
if(!reduced)sceneFigs.forEach(function(fig){if(!fig.classList.contains('in'))return;
var r=fig.getBoundingClientRect();if(r.bottom<0||r.top>innerHeight)return;
var py=((r.top+r.height/2)-innerHeight/2)*-0.03;py=Math.max(-16,Math.min(16,py));
fig.style.transform='translateY('+py.toFixed(1)+'px)';});
});},{passive:true});
/* suspense typography: lines sharpen as read */
var lines=document.querySelectorAll('.article-body>p,.article-body>h2');
if('IntersectionObserver' in window&&!reduced){var io=new IntersectionObserver(function(es){es.forEach(function(e){if(e.isIntersecting)e.target.classList.add('read')})},{threshold:.25,rootMargin:'0px 0px -12% 0px'});
lines.forEach(function(el){io.observe(el)});}else lines.forEach(function(el){el.classList.add('read')});
/* ---- beats data (parsed early so audio/apparition preloads can use it) ---- */
var dataEl=document.getElementById('beat-data'),beats=[];
try{beats=JSON.parse(dataEl?dataEl.textContent:'[]')}catch(e){}
/* ---- MP3 audio via <audio> elements (ambient loop + synced stingers) ---- */
var STING_MAP={'scream2':'scream2','whisper2':'whisper2','heartboom':'heartboom','glass':'glass','doorslam':'doorslam','breath':'breath','whisper':'whisper','whoosh':'whoosh','bell-toll':'bell','ship-bell':'ship-bell','creak':'creak','door-creak':'creak','thunder':'thunder','heartbeat':'heartbeat','fire-whoosh':'fire','wind-gust':'wind','signal-pulse':'signal','bubble':'bubble','laugh':'laugh','scream':'scream','knock':'knock','crash':'crash'};
var soundBtn=document.getElementById('sound-btn'),vol=document.getElementById('sound-vol');
var beginS=document.getElementById('begin-sound'),beginQ=document.getElementById('begin-silent');
var ambient=document.getElementById('ambient-audio');
var soundOn=false,soundStarting=false,wasOnBeforeHidden=false;
var stingCache={},activeStingers=[];
function volVal(){if(!vol)return 0.55;var v=parseFloat(vol.value);if(isNaN(v))v=55;return Math.min(1,Math.max(0,v/100));}
function setSoundUI(state){
 var L={on:'Sound on',retry:'Tap again for sound',off:'Sound off'};
 if(soundBtn){L.on=soundBtn.getAttribute('data-on')||L.on;L.retry=soundBtn.getAttribute('data-retry')||L.retry;L.off=soundBtn.getAttribute('data-off')||L.off;
  soundBtn.textContent=state==='on'?L.on:(state==='retry'?L.retry:L.off);
  soundBtn.setAttribute('aria-pressed',state==='on'?'true':'false');}
 if(beginS&&state!=='off')beginS.textContent=state==='on'?L.on:L.retry;}
function stingerSrc(name){return '/assets/audio/sting-'+(STING_MAP[name]||name)+'.mp3';}
function preloadStinger(name){if(!name)return;var src=stingerSrc(name);if(stingCache[src])return;
 var a=new Audio(src);a.preload='auto';stingCache[src]=a;try{a.load();}catch(e){}}
function preloadStingersLazily(){var seen={},names=[];
 beats.forEach(function(b){if(b.stinger&&!seen[b.stinger]){seen[b.stinger]=1;names.push(b.stinger);}});
 names.forEach(function(n,i){setTimeout(function(){preloadStinger(n);},300+i*250);});}
function playStinger(name){if(!soundOn||!name)return;var src=stingerSrc(name);
 var a=stingCache[src]?stingCache[src].cloneNode():new Audio(src);
 a.preload='auto';a.volume=Math.min(1,1.0*volVal());activeStingers.push(a);
 function done(){var i=activeStingers.indexOf(a);if(i>-1)activeStingers.splice(i,1);}
 a.addEventListener('ended',done);a.addEventListener('error',done);
 var pr=a.play();if(pr&&pr.catch)pr.catch(done);}
function ensureAmbient(){if(ambient)return ambient;
 if(!audioType)return null;
 ambient=document.createElement('audio');ambient.id='ambient-audio';
 ambient.src='/assets/audio/'+audioType+'.mp3';ambient.loop=true;ambient.preload='none';
 document.body.appendChild(ambient);return ambient;}
function showRetry(){soundOn=false;soundStarting=false;if(ambient)ambient.pause();setSoundUI('retry');
 try{localStorage.setItem('vl-sound','0')}catch(e){}}
function startAudio(){var amb=ensureAmbient();if(!amb){showRetry();return;}
 amb.loop=true;amb.volume=volVal();if(amb.error){try{amb.load();}catch(e){}}
 soundOn=true;soundStarting=true;setSoundUI('on');
 var pr;try{pr=amb.play();}catch(e){showRetry();return;}
 if(pr&&pr.then)pr.then(function(){soundStarting=false;
   try{localStorage.setItem('vl-sound','1')}catch(e){}}).catch(function(){if(soundOn)showRetry();});
 else soundStarting=false;
 preloadStingersLazily();preloadNextAsset(-1);}
function stopAudio(){soundOn=false;soundStarting=false;
 if(ambient)ambient.pause();
 activeStingers.slice().forEach(function(a){try{a.pause();}catch(e){}});activeStingers=[];
 setSoundUI('off');try{localStorage.setItem('vl-sound','0')}catch(e){}}
if(ambient)ambient.addEventListener('error',function(){if(soundStarting||soundOn)showRetry();});
if(soundBtn)soundBtn.addEventListener('click',function(){soundOn?stopAudio():startAudio();});
if(vol)vol.addEventListener('input',function(){var v=volVal();
 if(ambient)ambient.volume=v;
 activeStingers.forEach(function(a){a.volume=Math.min(1,0.8*v);});});
function scrollToStory(){var b=document.querySelector('.article-body');
 if(b)b.scrollIntoView({behavior:reduced?'auto':'smooth'});}
if(beginS)beginS.addEventListener('click',function(){
 if(soundOn){stopAudio();return;}startAudio();scrollToStory();});
if(beginQ)beginQ.addEventListener('click',function(){if(soundOn)stopAudio();scrollToStory();});
document.addEventListener('visibilitychange',function(){
 if(document.hidden){wasOnBeforeHidden=soundOn;
  if(soundOn){if(ambient)ambient.pause();
   activeStingers.slice().forEach(function(a){try{a.pause();}catch(e){}});}}
 else if(wasOnBeforeHidden&&soundOn&&ambient){
  var pr=ambient.play();if(pr&&pr.catch)pr.catch(function(){showRetry();});}});
setSoundUI('off');
/* ---- apparition approach + scroll beats ---- */
var app=document.getElementById('apparition'),appImg=app?app.querySelector('img'):null,bolt=document.getElementById('lightning');
var appTimer=null,preloadedAssets={};
function preloadAsset(asset){if(!asset||preloadedAssets[asset])return;preloadedAssets[asset]=1;
 var im=new Image();im.src='/assets/apparitions/'+asset+'.jpg';}
function preloadNextAsset(idx){var next=beats[idx+1];if(!next)return;
 preloadAsset(next.asset);preloadStinger(next.stinger);}
var appCount=0;
function showApparition(asset,effect){if(!app||!appImg||!asset||document.body.classList.contains('fx-off'))return;
 if(appTimer)clearTimeout(appTimer);
 app.className='';void app.offsetWidth;
 appImg.onerror=function(){app.className='';};
 appImg.src='/assets/apparitions/'+asset+'.jpg';
 appCount++;
 var origins=['','origin-tl','origin-tr','origin-bl','origin-br','origin-left','origin-right','origin-bottom'];
 var anims=['rush','lunge','creep','flickerin'];
 var origin=origins[Math.floor(Math.random()*origins.length)];
 var anim=anims[Math.floor(Math.random()*anims.length)];
 var scares=['scare-face','scare-hands','scare-elevator-girl','scare-watcher-window','scare-texas-figure'];
 if(appCount%3===0){var sc=scares[Math.floor(Math.random()*scares.length)];
  appImg.onerror=function(){appImg.onerror=function(){app.className='';};appImg.src='/assets/apparitions/'+asset+'.jpg';};
  appImg.src='/assets/apparitions/'+sc+'.jpg';}
 document.body.classList.remove('shaking');void document.body.offsetWidth;
 document.body.classList.add('shaking');setTimeout(function(){document.body.classList.remove('shaking')},560);
 if(navigator.vibrate)try{navigator.vibrate(60)}catch(e){}
 effect=effect||'';
 if(effect.indexOf('ship')>-1)anim='creep';
 if(effect.indexOf('fire')>-1||effect.indexOf('ember')>-1)anim='rush';
 var dur=anim==='creep'?4900:(anim==='rush'?3000:3700);
 app.className='show '+anim+(origin?' '+origin:'');
 appTimer=setTimeout(function(){app.className='';},dur);}
function fireBeat(beat,span,idx){var intensity=beat.intensity||2;
 if(span){span.classList.add('fired');
  if(intensity>=2){span.classList.remove('shaking');void span.offsetWidth;
   span.classList.add('shaking');setTimeout(function(){span.classList.remove('shaking')},1800);}}
 if(intensity>=2&&vig){vig.classList.remove('pulse');void vig.offsetWidth;
  vig.classList.add('pulse');setTimeout(function(){vig.classList.remove('pulse')},1750);}
 if((beat.effect==='lightning'||beat.effect==='flicker')&&bolt){bolt.classList.remove('flash');void bolt.offsetWidth;bolt.classList.add('flash');}
 if(beat.effect==='heartbeat'||beat.stinger==='heartbeat'){document.body.classList.add('heartbeat');setTimeout(function(){document.body.classList.remove('heartbeat')},4700);}
 showApparition(beat.asset,beat.effect);
 playStinger(beat.stinger);
 if(intensity>=3){var a=beat.asset||'';var extra=null;
  if(/ghost|figure|doctor|eyes|dancer/.test(a))extra='scream2';
  else if(/chair|wall|door|house|farm|attic/.test(a))extra='doorslam';
  else if(/wave|avalanche|ship|tank/.test(a))extra='glass';
  else if(/spheres|flare|signal/.test(a))extra='heartboom';
  else extra='whisper2';
  if(extra)setTimeout(function(){playStinger(extra)},650);}
 preloadNextAsset(idx);}
if(beats.length&&'IntersectionObserver' in window){
 var body=document.querySelector('.article-body');
 beats.forEach(function(beat,beatIdx){
  var walker=document.createTreeWalker(body,NodeFilter.SHOW_TEXT),node,found=null;
  while(node=walker.nextNode()){var idx=node.nodeValue.indexOf(beat.phrase);
   if(idx>-1&&node.parentElement.closest('.article-body')){found={node:node,idx:idx};break;}}
  if(!found)return;
  var span=document.createElement('span');span.className='beat';span.textContent=beat.phrase;
  var after=found.node.splitText(found.idx);after.nodeValue=after.nodeValue.slice(beat.phrase.length);
  found.node.parentNode.insertBefore(span,after);
  var fired=false;
  var bo=new IntersectionObserver(function(es){es.forEach(function(e){
   if(e.isIntersecting&&!fired){fired=true;fireBeat(beat,span,beatIdx);}
   if(!e.isIntersecting&&e.boundingClientRect.top>innerHeight)fired=false; /* re-arm scrolling back up */
  })},{threshold:.6,rootMargin:'-18% 0px -30% 0px'});
  bo.observe(span);});
 setTimeout(function(){preloadNextAsset(-1);},1500);
}
document.querySelectorAll('.copy-link').forEach(function(b){b.addEventListener('click',function(){
 var url=b.getAttribute('data-url');
 function done(){var o=b.textContent;b.textContent=b.getAttribute('data-copied')||'Copied';setTimeout(function(){b.textContent=o},1800);}
 if(navigator.clipboard&&navigator.clipboard.writeText)navigator.clipboard.writeText(url).then(done).catch(done);
 else{var t=document.createElement('textarea');t.value=url;document.body.appendChild(t);t.select();try{document.execCommand('copy')}catch(e){}t.remove();done();}
});});
/* 3D nav tilt toward cursor */
if(matchMedia('(hover:hover) and (pointer:fine)').matches&&!reduced){
 document.querySelectorAll('nav.main a,.drawer').forEach(function(el){
  el.addEventListener('pointermove',function(ev){var r=el.getBoundingClientRect();
   var x=(ev.clientX-r.left)/r.width-.5;el.style.transform='rotateX(0deg) rotateY('+(x*10).toFixed(1)+'deg) translateY(-5px) translateZ(26px)';});
  el.addEventListener('pointerleave',function(){el.style.transform='';});});}
})();
