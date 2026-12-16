const el=id=>document.getElementById(id);
let info,task,chosen,done=false;
async function api(url,body){
 const r=await fetch('/api/'+url,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
 const x=await r.json();
 if(!r.ok)throw Error(typeof x.detail==='string'?x.detail:'Vérifie la réponse saisie.');
 return x;
}
function button(t,fn){const b=document.createElement('button');b.textContent=t;b.onclick=fn;return b}
function update(){
 const local=el('mode').value==='local';
 el('notionbox').hidden=local;
 el('start').textContent=local?'Charger l’exercice':'Générer un QCM';
 el('help').textContent=local?'Un exercice par matière et par niveau. Change de niveau pour varier les questions.':info.courses?'Qwen utilise tes passages locaux. La génération peut prendre plusieurs minutes.':'Cours absents. Vérifie le chemin de course_chunks.jsonl.';
 el('notion').replaceChildren();
 const all=info.notions.filter(n=>n.subject===el('subject').value);
 const ready=all.filter(n=>info.available.includes(n.id));
 for(const n of ready)el('notion').add(new Option(n.chapter_title+' · '+n.name,n.id));
 if(!local && info.courses)el('help').textContent=info.warning||ready.length+' notions sur '+all.length+' avec un extrait candidat. Génération locale avec Qwen.';
 if(!ready.length)el('notion').add(new Option('Aucun extrait disponible',''));
}
async function progress(){
 const p=await api('progress');
 el('score').textContent=p.correct+' / '+p.total+' réussies';
 el('history').replaceChildren();
 if(!p.total)el('history').textContent='Aucune réponse enregistrée.';
 for(const h of p.history){
  const row=document.createElement('div');row.className='line';row.textContent=(h.ok?'✓  ':'À revoir · ')+h.topic;
  if(!h.ok)row.append(button('Réessayer',()=>load(h.id)));
  el('history').append(row);
 }
}
function display(){
 chosen='';done=false;
 el('topic').textContent=info.subjects[task.subject]+' · '+task.topic;
 el('type').textContent=(task.options.length?'QCM':'Nombre')+' · Niveau '+task.level;
 const [question,code]=task.question.split('\n\n');
 el('question').textContent=question;
 if(code){const p=document.createElement('pre');p.textContent=code;el('question').append(p)}
 el('answers').replaceChildren();
 task.options.forEach((x,i)=>{
  const b=button(x,()=>{if(done)return; chosen=x;for(const c of el('answers').children)c.setAttribute('aria-pressed',String(c===b))});
  const label=document.createElement('span'); label.className='letter';label.textContent='ABCD'[i];
  b.prepend(label);b.className='option';b.setAttribute('aria-pressed','false');el('answers').append(b)
 });
 if(!task.options.length){const inp=document.createElement('input');inp.placeholder='Ta réponse numérique';inp.setAttribute('aria-label',inp.placeholder);inp.oninput=()=>chosen=inp.value;el('answers').append(inp)}
 el('result').hidden=el('clue').hidden=true;el('hint').hidden=false;
 el('submit').textContent='Vérifier ma réponse';
 el('notice').textContent=task.generated?'Question générée par IA. Vérifie le corrigé avec le passage du cours.':'';
}
async function busy(fn){
 if(document.body.getAttribute('aria-busy')==='true')return;
 document.body.setAttribute('aria-busy','true');
 document.querySelectorAll('button,select,input').forEach(b=>b.disabled=true);
 try{await fn()}catch(e){el('notice').textContent=e.message}
 finally{document.body.removeAttribute('aria-busy');document.querySelectorAll('button,select,input').forEach(b=>b.disabled=false);if(done)el('answers').querySelectorAll('button,input').forEach(b=>b.disabled=true)}
}
function load(retry=''){return busy(async()=>{
 el('notice').textContent='Préparation en cours…';
 task=await api('tasks',{subject:el('subject').value,level:+el('level').value,mode:el('mode').value,notion:el('notion').value,retry});
 display()
})}
el('start').onclick=()=>load();
el('hint').onclick=()=>busy(async()=>{const a=await api('tasks/'+task.id+'/hint');el('clue').textContent=a.hint;el('clue').hidden=false});
el('submit').onclick=()=>{
 if(done){
  if(!task.generated){el('mode').value='local';el('subject').value=task.subject;el('level').value=task.level%3+1;update()}
  return load()
 }
 if(!chosen.trim()){el('notice').textContent='Choisis ou saisis une réponse.';return}
 busy(async()=>{
  const a=await api('tasks/'+task.id+'/answer',{value:chosen});
  done=true;el('hint').hidden=true;
  const r=el('result');r.hidden=false;r.className='note '+(a.ok?'success':'error');
  r.textContent=(a.ok?'Bonne réponse !':'À revoir · Solution : '+a.key)+'\n'+a.why+'\n\n'+a.source+(a.quote?'\n« '+a.quote+' »':'');
  el('notice').textContent=task.generated?'La présence de l’extrait a été contrôlée. Le corrigé reste à vérifier.':'';
  el('submit').textContent=task.generated?'Autre question':task.level===3?'Revenir au niveau 1':'Niveau suivant';
  await progress()
 })
};
(async()=>{
 info=await api('info');
 for(const [id,name] of Object.entries(info.subjects))el('subject').add(new Option(name,id));
 el('subject').onchange=el('mode').onchange=update;update();await progress();await load();
})().catch(e=>el('notice').textContent=e.message);
