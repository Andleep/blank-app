(function(){'use strict';
var box=document.querySelector('.comments');if(!box)return;
var slug=box.getAttribute('data-slug'),lang=box.getAttribute('data-lang')||'en';
var list=box.querySelector('.comment-list'),form=box.querySelector('.comment-form'),msg=box.querySelector('.comment-msg');
var STR={ar:{none:'لا آراء بعد. كن أول من يكتب.',sent:'نُشر رأيك. شكراً لك.',err:'تعذّر النشر الآن. حاول مجدداً.',held:'وصل رأيك وسيظهر بعد المراجعة.'},
en:{none:'No opinions yet. Be the first to write.',sent:'Published. Thank you.',err:'Could not publish right now. Try again.',held:'Received — it will appear after moderation.'},
es:{none:'Aún no hay opiniones.',sent:'Publicado. Gracias.',err:'No se pudo publicar.',held:'Recibido; aparecerá tras moderación.'},
fr:{none:'Aucun avis pour le moment.',sent:'Publié. Merci.',err:'Publication impossible.',held:'Reçu ; visible après modération.'},
de:{none:'Noch keine Meinungen.',sent:'Veröffentlicht. Danke.',err:'Fehlgeschlagen.',held:'Erhalten; erscheint nach Prüfung.'}};
var T=STR[lang]||STR.en;
function render(items){
 list.textContent='';
 if(!items||!items.length){var p=document.createElement('p');p.className='meta';p.textContent=T.none;list.appendChild(p);return;}
 items.forEach(function(c){
  var d=document.createElement('div');d.className='comment';
  var b=document.createElement('b');b.textContent=c.name;d.appendChild(b);
  var t=document.createElement('time');try{t.textContent=new Date(c.created_at).toLocaleDateString(lang==='ar'?'ar-EG':lang);}catch(e){t.textContent='';}d.appendChild(t);
  var p=document.createElement('p');p.textContent=c.body;d.appendChild(p);
  list.appendChild(d);});
}
function load(){
 fetch('/api/comments?slug='+encodeURIComponent(slug),{headers:{'accept':'application/json'}})
 .then(function(r){if(!r.ok)throw 0;return r.json();})
 .then(function(d){render(d.comments||[]);})
 .catch(function(){render([]);});
}
form.addEventListener('submit',function(e){
 e.preventDefault();msg.textContent='';
 var fd=new FormData(form);
 var payload={slug:slug,name:(fd.get('name')||'').toString().trim(),body:(fd.get('body')||'').toString().trim(),website:(fd.get('website')||'').toString()};
 if(!payload.name||!payload.body)return;
 var btn=form.querySelector('button');btn.disabled=true;
 fetch('/api/comments',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(payload)})
 .then(function(r){return r.json().then(function(d){return{ok:r.ok,d:d};});})
 .then(function(res){
   btn.disabled=false;
   if(res.ok){msg.textContent=res.d&&res.d.status==='pending'?T.held:T.sent;form.reset();load();}
   else msg.textContent=(res.d&&res.d.error)||T.err;})
 .catch(function(){btn.disabled=false;msg.textContent=T.err;});
});
load();
})();