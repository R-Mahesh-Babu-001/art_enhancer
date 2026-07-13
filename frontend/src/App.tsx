import {useEffect,useRef,useState} from 'react';
import {Aperture,Check,ChevronRight,CircleAlert,Download,FileImage,History,ImagePlus,LoaderCircle,LockKeyhole,ScanText,Sparkles,Trash2} from 'lucide-react';

type Job={id:string;pipeline:string;status:'queued'|'running'|'complete'|'failed';progress:number;message:string;created_at:string;input_url?:string;output_url?:string};

export default function App(){
  const [file,setFile]=useState<File|null>(null);
  const [preview,setPreview]=useState('');
  const [active,setActive]=useState<Job|null>(null);
  const [jobs,setJobs]=useState<Job[]>([]);
  const [online,setOnline]=useState(false);
  const [error,setError]=useState('');
  const [compare,setCompare]=useState(50);
  const inputRef=useRef<HTMLInputElement>(null);

  const refresh=async()=>{try{const [capRes,jobsRes]=await Promise.all([fetch('/api/capabilities'),fetch('/api/jobs')]);const caps=await capRes.json();const list:Job[]=await jobsRes.json();setOnline(caps.local?.signature_style?.status==='ready');setJobs(list.filter(job=>job.pipeline==='signature-style'));setActive(old=>old?list.find(job=>job.id===old.id)||old:old)}catch{setOnline(false)}};
  useEffect(()=>{refresh();const timer=setInterval(refresh,2200);return()=>clearInterval(timer)},[]);
  useEffect(()=>()=>{if(preview)URL.revokeObjectURL(preview)},[preview]);

  const submit=async(next:File)=>{
    if(!next.type.match(/^image\/(png|jpeg|webp)$/)){setError('Choose a PNG, JPEG, or WebP manga page.');return}
    setFile(next);setPreview(URL.createObjectURL(next));setError('');setActive(null);
    const body=new FormData();body.append('image',next);
    try{const response=await fetch('/api/jobs',{method:'POST',body});const job=await response.json();if(!response.ok)throw new Error(job.detail||'Conversion could not start');setActive(job);refresh()}catch(reason){setError(reason instanceof Error?reason.message:'Conversion could not start')}
  };
  const remove=async(id:string)=>{await fetch(`/api/jobs/${id}`,{method:'DELETE'});if(active?.id===id){setActive(null);setFile(null);setPreview('')}refresh()};
  const result=active?.status==='complete'?active.output_url:'';
  const source=preview||active?.input_url||'';
  const time=(value:string)=>new Intl.DateTimeFormat(undefined,{hour:'2-digit',minute:'2-digit'}).format(new Date(value));

  return <div className="signatureApp">
    <header className="signatureHeader">
      <div className="signatureBrand"><span><Aperture size={21}/></span><div><b>MANGA FORGE</b><small>HOUSE STYLE CONVERTER</small></div></div>
      <div className={`engineStatus ${online?'ready':''}`}><i/>{online?'House style engine ready':'Engine starting'}</div>
      <div className="styleLock"><LockKeyhole size={15}/> Fixed style · dialogue protected</div>
    </header>

    <main className="signatureWorkspace">
      <aside className="styleRail">
        <span className="railStep">THE ONLY OUTPUT STYLE</span>
        <h1>Modern digital<br/>seinen realism.</h1>
        <p>Every page is semantically redrawn with believable anatomy, photorealistic environments, thin linework, soft grayscale shading, and calm cinematic framing.</p>
        <div className="styleSpecimen" aria-label="House style preview"><div className="mountains"/><div className="sun"/><div className="house"/><div className="tone toneA"/><div className="tone toneB"/></div>
        <div className="styleRules">
          <article><span><Sparkles size={16}/></span><div><b>Semantic page redraw</b><small>Anatomy, environments, linework, shading, and texture are rebuilt.</small></div></article>
          <article><span><ScanText size={16}/></span><div><b>Dialogue remains original</b><small>Bubble interiors, borders, and text are copied back from the input pixels.</small></div></article>
          <article><span><LockKeyhole size={16}/></span><div><b>Always the same direction</b><small>Every upload uses this house style automatically.</small></div></article>
        </div>
        <div className="privacyNote"><i/><span><b>100% local processing</b><small>Your pages never leave this computer.</small></span></div>
      </aside>

      <section className="conversionStage">
        <div className="stageHeader"><div><span>PAGE CONVERTER</span><b>{file?.name||'New manga page'}</b></div>{active&&<em className={active.status}>{active.status}</em>}</div>
        {!source?<button className="signatureDrop" disabled={!online} onClick={()=>inputRef.current?.click()} onDragOver={event=>event.preventDefault()} onDrop={event=>{event.preventDefault();const dropped=event.dataTransfer.files[0];if(dropped)submit(dropped)}}>
          <span className="uploadGlyph"><FileImage size={40}/><i/></span><h2>Drop in any manga image</h2><p>It will immediately be converted into the locked house style.</p><strong><ImagePlus size={17}/> Choose manga page</strong><small>PNG, JPEG, or WebP · Up to 30 MB</small>
        </button>:<div className="resultCanvas">
          {result?<div className="signatureCompare" style={{'--split':`${compare}%`} as React.CSSProperties}><img src={source}/><div><img src={result}/></div><span className="compareLine"><i>↔</i></span><input aria-label="Compare original and styled image" type="range" min="0" max="100" value={compare} onChange={event=>setCompare(Number(event.target.value))}/><b className="originalTag">ORIGINAL</b><b className="resultTag">HOUSE STYLE</b></div>:<img src={source} className="pendingSource"/>}
          {active&&active.status!=='complete'&&<div className={`conversionOverlay ${active.status}`}>{active.status==='failed'?<CircleAlert/>:<LoaderCircle className="spin"/>}<h3>{active.status==='failed'?'Conversion stopped':'Re-inking your page'}</h3><p>{active.message}</p>{active.status!=='failed'&&<div className="signatureProgress"><i style={{width:`${Math.max(active.progress,12)}%`}}/></div>}</div>}
          <button className="replacePage" onClick={()=>inputRef.current?.click()}><ImagePlus size={15}/> Convert another page</button>
        </div>}
        <input ref={inputRef} hidden type="file" accept="image/png,image/jpeg,image/webp" onChange={event=>{const chosen=event.target.files?.[0];if(chosen)submit(chosen);event.target.value=''}}/>
        {error&&<div className="signatureError"><CircleAlert size={16}/>{error}</div>}
        <footer className="signatureFooter"><div><LockKeyhole size={16}/><span><b>Dialogue preservation is always on</b><small>No OCR, rewriting, or font replacement</small></span></div>{result?<a href={result} download><Download size={18}/> Download converted PNG</a>:<span className="automatic"><Sparkles size={15}/> Conversion starts automatically</span>}</footer>
      </section>

      <aside className="signatureHistory"><div className="historyTitle"><History size={17}/><b>Converted pages</b></div><div className="signatureJobs">{jobs.length===0?<div className="noJobs"><FileImage/><b>No pages yet</b><small>Your converted pages will stay here.</small></div>:jobs.map(job=><article className={active?.id===job.id?'active':''} key={job.id} onClick={()=>{setFile(null);setPreview('');setActive(job)}}>{job.output_url||job.input_url?<img src={job.output_url||job.input_url}/>:<span/>}<div><b>House style page</b><small>{time(job.created_at)} · {job.status}</small></div>{job.status==='complete'?<Check className="done"/>:<LoaderCircle className="spin"/>}<button onClick={event=>{event.stopPropagation();remove(job.id)}}><Trash2 size={13}/></button></article>)}</div></aside>
    </main>
  </div>
}
