export default function({parentElement, data, setStateValue}) {
  const canvas=parentElement.querySelector('#canvas'), ctx=canvas.getContext('2d');
  const tool=parentElement.querySelector('#tool'), label=parentElement.querySelector('#label');
  const status=parentElement.querySelector('#status'), image=new Image();
  let boxes=structuredClone(data.boxes || []), selected=data.selected_index ?? -1, start=null, before=null, preview=null;
  tool.value=data.tool || 'draw';
  tool.onchange=()=>setStateValue('tool',tool.value);
  label.replaceChildren();
  for(const name of data.classes){const option=document.createElement('option');option.value=name;option.textContent=name;label.appendChild(option);}
  function draw(){
    if(!image.naturalWidth)return;
    ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0,canvas.width,canvas.height);
    const sx=canvas.width/image.naturalWidth,sy=canvas.height/image.naturalHeight;
    const all=preview ? [...boxes,preview] : boxes;
    all.forEach((item,index)=>{const [x1,y1,x2,y2]=item.box;ctx.strokeStyle=index===selected?'#42e5ef':'#ff6550';ctx.lineWidth=2;ctx.strokeRect(x1*sx,y1*sy,(x2-x1)*sx,(y2-y1)*sy);ctx.fillStyle=ctx.strokeStyle;ctx.font='12px sans-serif';ctx.fillText(item.class_name,x1*sx,Math.max(12,y1*sy-4));});
    status.textContent=`${boxes.length} box(es). Drag to draw; select/move to reposition. Review every label before marking complete.`;
  }
  function publish(){setStateValue('boxes',structuredClone(boxes));setStateValue('selected_index',selected);draw();}
  function point(event){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(image.naturalWidth,(event.clientX-r.left)/r.width*image.naturalWidth)),Math.max(0,Math.min(image.naturalHeight,(event.clientY-r.top)/r.height*image.naturalHeight))];}
  image.onload=()=>{canvas.width=Math.min(900,image.naturalWidth);canvas.height=Math.round(image.naturalHeight*canvas.width/image.naturalWidth);if(selected>=0&&boxes[selected])label.value=boxes[selected].class_name;draw();};image.src=data.image;
  canvas.onpointerdown=event=>{start=point(event);canvas.setPointerCapture(event.pointerId);if(tool.value==='move'){selected=boxes.findLastIndex(item=>start[0]>=item.box[0]&&start[0]<=item.box[2]&&start[1]>=item.box[1]&&start[1]<=item.box[3]);before=selected>=0?[...boxes[selected].box]:null;if(selected>=0)label.value=boxes[selected].class_name;draw();}};
  canvas.onpointermove=event=>{if(!start)return;const p=point(event);if(tool.value==='move'&&before){let dx=p[0]-start[0],dy=p[1]-start[1];dx=Math.max(-before[0],Math.min(image.naturalWidth-before[2],dx));dy=Math.max(-before[1],Math.min(image.naturalHeight-before[3],dy));boxes[selected].box=before.map((v,i)=>Math.round((v+(i%2?dy:dx))*10)/10);}else if(tool.value==='draw'){preview={class_name:label.value,box:[Math.min(start[0],p[0]),Math.min(start[1],p[1]),Math.max(start[0],p[0]),Math.max(start[1],p[1])].map(v=>Math.round(v*10)/10)};}draw();};
  canvas.onpointerup=()=>{if(!start)return;if(preview&&preview.box[2]-preview.box[0]>=1&&preview.box[3]-preview.box[1]>=1){boxes.push(preview);selected=boxes.length-1;}preview=null;start=null;before=null;publish();};
  canvas.onpointercancel=()=>{start=null;preview=null;if(before&&selected>=0)boxes[selected].box=before;before=null;draw();};
  label.onchange=()=>{if(tool.value==='move'&&selected>=0){boxes[selected].class_name=label.value;publish();}};
  parentElement.querySelector('#remove').onclick=()=>{if(selected>=0){boxes.splice(selected,1);selected=-1;publish();}};
  parentElement.querySelector('#clear').onclick=()=>{boxes=[];selected=-1;publish();};
  return ()=>{image.onload=null;canvas.onpointerdown=null;canvas.onpointermove=null;canvas.onpointerup=null;canvas.onpointercancel=null;};
}
