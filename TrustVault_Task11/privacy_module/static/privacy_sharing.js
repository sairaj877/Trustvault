const $=id=>document.getElementById(id);let cur=null,dets=[],removed=new Set(),manual=[],drag=null;
const api=(u,o)=>fetch(u,o).then(async r=>{const j=await r.json().catch(()=>({error:'Server error'}));if(!r.ok)throw new Error(j.error||'Request failed');return j});
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const rows=(el,o)=>$(el).innerHTML=Object.entries(o).map(([k,v])=>`<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join('');
function showCurrent(j,faces=0,plates=0){$('stats').classList.remove('hidden');$('stats').innerHTML=[
['Current file',j.name],['Media',j.kind+' · '+j.width+' × '+j.height],['Faces redacted',faces],['Plates redacted',plates]
].map(([k,v])=>`<div class="stat"><b>${esc(v)}</b><small>${k}</small></div>`).join('')}
const opts=()=>({id:cur.id,faces:$('oFaces').checked,plates:$('oPlates').checked,fallback:$('oFallback').checked,method:$('oMethod').value,intensity:$('oInt').value,confidence:+$('oConf').value});
$('oConf').oninput=()=>$('oConfV').textContent=(+$('oConf').value).toFixed(2);
['Img','Vid'].forEach(k=>{const d=$('drop'+k),f=$('file'+k);f.onchange=()=>f.files[0]&&upload(f.files[0]);
d.ondragover=e=>{e.preventDefault();d.classList.add('over')};d.ondragleave=()=>d.classList.remove('over');
d.ondrop=e=>{e.preventDefault();d.classList.remove('over');e.dataTransfer.files[0]&&upload(e.dataTransfer.files[0])}});
function upload(file){const fd=new FormData();fd.append('file',file);$('upMsg').textContent='';$('upMsg').className='msg';$('upbar').classList.remove('hidden');
const x=new XMLHttpRequest();x.open('POST','/api/privacy/upload');x.upload.onprogress=e=>{if(e.lengthComputable)$('upbar').firstChild.style.width=(100*e.loaded/e.total)+'%'};
x.onload=()=>{$('upbar').classList.add('hidden');let j={};try{j=JSON.parse(x.responseText)}catch(e){}
if(x.status!=200){$('upMsg').textContent=j.error||'Upload failed.';return}
cur=j;removed=new Set();manual=[];['prog','cmp','rep'].forEach(i=>$(i).classList.add('hidden'));$('upMsg').textContent='Uploaded as '+j.id+' ('+j.kind+' detected).';$('upMsg').className='msg ok';
showCurrent(j);
const o={'Processing ID':j.id,'Type':j.kind,'Filename':j.name,'Size (bytes)':j.size,'Resolution':j.width+' x '+j.height,'Original SHA-256':j.sha256};
if(j.kind=='video'){o['Duration (s)']=j.duration_seconds;o['FPS']=j.fps;o['Frames']=j.frames}
rows('infoT',o);$('info').classList.remove('hidden');$('settings').classList.remove('hidden');$('start').disabled=false;
$('editor').classList.toggle('hidden',j.kind!='image');
if(j.kind=='image'){$('eimg').onload=()=>{const c=$('cv');c.width=$('eimg').clientWidth;c.height=$('eimg').clientHeight;preview()};$('eimg').src='/api/privacy/original/'+j.id}};
x.onerror=()=>{$('upbar').classList.add('hidden');$('upMsg').textContent='Network error during upload.'};x.send(fd)}
async function preview(){try{const r=await api('/api/privacy/analyze',{method:'POST',body:JSON.stringify(opts())});dets=r.detections;removed=new Set();$('upMsg').textContent=dets.length+' region(s) detected.';$('upMsg').className='msg ok'}catch(e){dets=[];$('upMsg').textContent=e.message;$('upMsg').className='msg'}draw()}
$('reDet').onclick=preview;
function sc(){return $('eimg').naturalWidth/$('eimg').clientWidth}
function draw(){const c=$('cv'),g=c.getContext('2d'),s=sc();g.clearRect(0,0,c.width,c.height);g.lineWidth=3;
dets.forEach((d,i)=>{g.strokeStyle=removed.has(i)?'#9ca3af':'#dc2626';g.strokeRect(...d.box.map(v=>v/s))});
manual.forEach(b=>{g.strokeStyle='#1d4ed8';g.strokeRect(...b.map(v=>v/s))});if(drag){g.strokeStyle='#1d4ed8';g.strokeRect(...drag)}}
const pos=e=>{const r=$('cv').getBoundingClientRect();return[e.clientX-r.left,e.clientY-r.top]};
$('cv').onmousedown=e=>{const[x,y]=pos(e);drag=[x,y,0,0]};
$('cv').onmousemove=e=>{if(!drag)return;const[x,y]=pos(e);drag[2]=x-drag[0];drag[3]=y-drag[1];draw()};
$('cv').onmouseup=e=>{if(!drag)return;const[x,y,w,h]=drag,s=sc();drag=null;
if(Math.abs(w)<6&&Math.abs(h)<6){const i=dets.findIndex(d=>x*s>=d.box[0]&&x*s<=d.box[0]+d.box[2]&&y*s>=d.box[1]&&y*s<=d.box[1]+d.box[3]);if(i>=0)removed.has(i)?removed.delete(i):removed.add(i)}
else manual.push([Math.round(Math.min(x,x+w)*s),Math.round(Math.min(y,y+h)*s),Math.round(Math.abs(w)*s),Math.round(Math.abs(h)*s)]);draw()};
$('start').onclick=async()=>{try{$('start').disabled=true;$('upMsg').textContent='';
await api('/api/privacy/manual-redaction',{method:'POST',body:JSON.stringify({id:cur.id,remove:[...removed],manual:cur.kind=='image'?manual.map(b=>({box:b})):[]})});
await api('/api/privacy/process',{method:'POST',body:JSON.stringify(opts())});$('prog').classList.remove('hidden');poll()}catch(e){$('upMsg').textContent=e.message;$('upMsg').className='msg';$('start').disabled=false}};
async function poll(){const s=await api('/api/privacy/status/'+cur.id);const p=s.total?Math.min(100,100*s.frame/s.total):0;$('pbar').style.width=p+'%';
$('pTxt').textContent=`${s.status}: frame ${s.frame} of ${s.total} | faces ${s.faces} | number plates ${s.plates}`;
showCurrent(cur,s.faces,s.plates);
if(s.status=='Processing'){setTimeout(poll,800);return}$('pbar').style.width='100%';
if(s.status.startsWith('Completed'))finish(s);else{$('pTxt').textContent=s.status+': '+(s.error||'');$('pTxt').className='msg';$('start').disabled=false}loadHist()}
async function finish(s){const v=cur.kind=='video',tag=(u)=>v?`<video controls preload="metadata" src="${u}"></video>`:`<img src="${u}" alt="">`;
$('pOrig').innerHTML=tag('/api/privacy/original/'+cur.id);$('pRed').innerHTML=tag('/api/privacy/download/'+cur.id+'?inline=1');
$('dl').href='/api/privacy/download/'+cur.id;$('dlRep').href='/api/privacy/report/'+cur.id;$('cmp').classList.remove('hidden');
const r=await (await fetch('/api/privacy/report/'+cur.id)).json();
rows('repT',{'Processing ID':r.processing_id,'File type':r.file_type,'Original filename':r.original_filename,'Redacted filename':r.redacted_filename,'Original SHA-256':r.original_sha256,'Redacted SHA-256':r.redacted_sha256,
'Original integrity verified':r.original_integrity_verified,'Frames processed':r.detection_summary.frames_processed,'Faces redacted':r.detection_summary.faces_redacted,'Number plates redacted':r.detection_summary.number_plates_redacted,
'Method / intensity':r.redaction_settings.method+' / '+r.redaction_settings.intensity,'Confidence':r.redaction_settings.confidence_threshold,'Face model':r.detection_models.face,'Plate model':r.detection_models.plate,
'Manual corrections':r.manual_corrections.length,'Processing seconds':r.processing_seconds,'Completed':r.processing_completed,'Status':r.processing_status});
const visibleWarnings=r.warnings.filter(w=>!/^((Face|Plate) seen in only one detection \(frame \d+\):)/.test(w));
$('warns').innerHTML=visibleWarnings.map(w=>`<div class="warn">${esc(w)}</div>`).join('')+`<div class="warn">${esc(r.coverage_statement)}</div>`;$('rep').classList.remove('hidden')}
async function loadHist(){const h=await api('/api/privacy/history');
$('hist').innerHTML='<tr><th>ID</th><th>Type</th><th>File</th><th>Status</th><th>Faces</th><th>Plates</th></tr>'+h.items.map(i=>`<tr><td>${i.id}</td><td>${i.kind}</td><td>${esc(i.orig_name)}</td><td>${esc(i.status)}</td><td>${i.faces}</td><td>${i.plates}</td></tr>`).join('')}
loadHist();
