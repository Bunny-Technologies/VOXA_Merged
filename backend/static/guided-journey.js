/* Guided workspace: existing endpoints, shared selections, no runtime provider overrides. */
(() => {
  const el = id => document.getElementById(id);
  const campaign = () => el('vCampaign').value;
  const language = () => el('journeyLanguage').value;
  const status = (id, text) => { el(id).textContent = text; };
  const campaignKey = c => String(c.campaign_id || c.id || '');
  const sync = () => {
    for (const id of ['vContactCampaign','vTestCampaign','vPlanCampaign']) el(id).value = campaign();
    for (const id of ['vLanguage','obLang','testLanguage']) el(id).value = language();
    el('vUpload').elements.default_language.value = language();
    voxaSelectedId = campaign();
  };
  const selectCampaignLanguage = () => {
    const c = voxaBackendCampaigns.find(x => campaignKey(x) === campaign());
    const lang = c?.default_language || c?.config?.default_language;
    if (lang && Array.from(el('journeyLanguage').options).some(o => o.value === lang)) el('journeyLanguage').value = lang;
    sync();
  };
  const clearCampaignView = () => {
    status('vCampaignDetail','Review the selected campaign.');
    status('vContactResults','Select View imported contacts.');
    voxaCallId = ''; el('vSend').disabled = true; el('micButton').disabled = true; el('turnText').disabled = true;
    status('vTranscript','Start a conversation for this campaign.');
    el('stopVoice').click();
  };
  el('vCampaign').onchange = () => { selectCampaignLanguage(); clearCampaignView(); };
  el('journeyLanguage').onchange = () => { sync(); clearCampaignView(); };
  const sequence = [['campaigns','Upload and approve campaign'],['voices','Select speech models and preview voices'],['telephony','Review calling provider'],['audience','Import call contacts'],['playground','Test the agent'],['operations','Place outbound call'],['insights','Review call records']];
  renderHome = function () {
    status('kAgents',voxaBackendCampaigns.length);
    status('kCampaigns',voxaBackendCampaigns.filter(c=>c.status==='APPROVED').length);
    status('kStack',`${state.selected.stt || '—'} / ${state.selected.tts || '—'}`);
    el('journey').replaceChildren(...sequence.map(([id,label],i)=>{
      const row=document.createElement('div'); row.className='keyval';
      const text=document.createElement('span');text.textContent=`${String(i+1).padStart(2,'0')}   ${label}`;
      const button=document.createElement('button');button.className='btn tiny secondary';button.textContent='Open →';button.onclick=()=>page(id);row.append(text,button);return row;
    }));
    el('homeCampaigns').replaceChildren(...voxaBackendCampaigns.map(c=>{
      const tr=document.createElement('tr');for(const value of [c.campaign_name||c.name||campaignKey(c),c.default_language||c.config?.default_language||'—',c.status==='APPROVED'?'Approved':'Review needed',c.status||'DRAFT']){const td=document.createElement('td');td.textContent=value;tr.append(td);}return tr;
    }));
    if(!voxaBackendCampaigns.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=4;td.className='empty';td.textContent='Upload your first campaign.';tr.append(td);el('homeCampaigns').append(tr);}
  };
  let catalogue = {};
  function preferredModels(){
    const alias = {'Google Cloud':'Google Cloud Speech','Azure Speech':'Azure AI Speech'};
    for(const [kind,id] of [['stt','preferredSttModel'],['tts','preferredTtsModel']]){
      const provider=state.selected[kind]; const entries=catalogue[kind]||[];
      const item=entries.find(p=>p.provider===provider)||entries.find(p=>p.provider===alias[provider]);
      const options=item?.models||[];const select=el(id);select.replaceChildren(...(options.length?options.map(x=>new Option(x,x)):[new Option('No model available','')]));
      state.preferredModels ||= {};const prior=state.preferredModels[kind];if(options.includes(prior?.model)&&prior.provider===provider)select.value=prior.model;
      select.disabled=!options.length;select.onchange=()=>{state.preferredModels[kind]={provider,model:select.value};persist();};
    }
  }
  const baseRenderProviders=renderProviders;
  renderProviders=function(){baseRenderProviders();preferredModels();};
  el('providerSearch').oninput=renderProviders;el('modelLanguage').onchange=renderProviders;
  const baseSaveStack=el('saveStack').onclick;
  el('saveStack').onclick=()=>{state.preferredModels ||= {};for(const [kind,id] of [['stt','preferredSttModel'],['tts','preferredTtsModel']])state.preferredModels[kind]={provider:state.selected[kind],model:el(id).value};baseSaveStack();};
  const baseRefresh=voxaRefreshAll;
  voxaRefreshAll=async function(){
    const prior=campaign();await baseRefresh();if(prior&&voxaBackendCampaigns.some(c=>campaignKey(c)===prior))el('vCampaign').value=prior;
    if(!prior)selectCampaignLanguage();else sync();renderHome();
    try{
      const [cat,ready]=await Promise.all([voxaReq('/api/providers/catalog'),voxaReq('/api/providers/status')]);catalogue=cat.catalog||{};preferredModels();
      status('journeyDialStatus',ready.live_calling_enabled?'Enabled':'Disabled');
      status('vModelStatus','Current outbound speech: Sarvam STT and TTS. Other selections are saved preferences; supported voice samples can be played below.');
      status('vTelephonyStatus',ready.configured?.Exotel?'Exotel credentials configured. Confirm call readiness with an authorized call.':'Exotel requires configuration before calling.');
    }catch(e){status('journeyDialStatus','Unavailable');}
  };
  el('vRefresh').onclick=voxaRefreshAll;
  el('vUpload').onsubmit=async e=>{
    e.preventDefault();sync();status('vUploadResult','Uploading campaign…');
    try{const d=await voxaReq('/campaigns/upload',{method:'POST',body:new FormData(e.target)});status('vUploadResult',compiledDialogue(d));await voxaRefreshAll();const id=campaignKey(d);if(id){el('vCampaign').value=id;selectCampaignLanguage();clearCampaignView();status('vCampaignDetail',compiledDialogue(d));}toast('Campaign uploaded. Review and approve it.');}catch(err){voxaError('vUploadResult',err);}
  };
  // Contact store returns masked numbers; do not reconstruct or expose them.
  const renderContacts = async () => {
    if(!campaign())return toast('Select a campaign first.');
    try{const d=await voxaReq('/api/contacts/'+encodeURIComponent(campaign()));status('vContactResults',`${d.total} contact(s)\n`+(d.items||[]).map(x=>`${x.customer_name||'Contact'} | ${x.phone_masked} | ${x.language} | ${x.dnc?'Do not call':x.consent_status}`).join('\n'));}catch(e){voxaError('vContactResults',e);}
  };
  el('vContactsRefresh').onclick=renderContacts;
  el('vImport').onclick=async()=>{
    if(!campaign()||!el('vContactsFile').files[0])return toast('Select a campaign and contact file.');
    if(!el('vContactConsent').checked)return toast('Confirm documented permission before importing.');
    if(!confirm('Import these contacts? No calls will be placed.'))return;
    const fd=new FormData();fd.append('file',el('vContactsFile').files[0]);fd.append('consent_confirmed','true');
    try{const d=await voxaReq('/api/contacts/import/'+encodeURIComponent(campaign()),{method:'POST',body:fd});status('vContactResults',`Imported: ${d.imported}\nInvalid: ${d.invalid_rows}\nDuplicates: ${d.duplicates}\nConsent not confirmed: ${d.consent_not_confirmed}\nDo not call: ${d.suppressed_dnc}\n${(d.errors||[]).map(x=>`Row ${x.row}: ${x.reason}`).join('\n')}`);el('vContactConsent').checked=false;}catch(e){voxaError('vContactResults',e);}
  };
  function addTurn(who,text){const p=document.createElement('p');p.style.whiteSpace='pre-wrap';p.textContent=`${who}: ${text}`;el('vTranscript').append(p);}
  function enableTest(active){el('vSend').disabled=!active;el('micButton').disabled=!active;el('turnText').disabled=!active;}
  let busy=false;
  async function reply(d){const text=voxaResponseText(d);addTurn('VOXA agent',text);enableTest(!d.end_call);try{await window.voxaSpeech.play(text,d.reply_language||language());status('testSpeechStatus',d.end_call?'Conversation ended.':'Listen, then respond.');}catch(e){status('testSpeechStatus','Audio: '+e.message);}}
  async function send(text){if(!voxaCallId||busy||el('vSend').disabled)return;busy=true;enableTest(false);try{addTurn('Customer',text);const d=await voxaPost('/chat-turn?include_audio=false',{call_id:voxaCallId,text,language:language()});await reply(d);}catch(e){status('testSpeechStatus',e.message);enableTest(true);}finally{busy=false;}}
  el('vStart').onclick=async()=>{if(!campaign()||busy)return;busy=true;enableTest(false);el('stopVoice').click();try{const d=await voxaPost('/start-local-call?include_audio=false',{campaign_id:campaign(),customer_id:'LOCAL_UI_TEST',customer_name:el('vCustomer').value.trim()||'Local Tester',preferred_language:language(),variables:{}});voxaCallId=d.call_id||d.session_id||'';if(!voxaCallId)throw Error('No call session returned.');el('vTranscript').replaceChildren();await reply(d);}catch(e){status('testSpeechStatus',e.message);}finally{busy=false;}};
  el('vSend').onclick=()=>{const text=el('vMessage').value.trim();if(text){el('vMessage').value='';send(text);}};
  window.voxaSpeech.bind(send,e=>status('testSpeechStatus',e.message));
  // Track only attempt IDs in this browser session, never credentials or full contact numbers.
  const historyKey='voxaGuidedAttempts';
  const getIds=()=>{try{return JSON.parse(sessionStorage.getItem(historyKey)||'[]');}catch{return [];}};
  const remember=()=>{const id=sessionStorage.getItem('voxaOutboundAttempt');if(id){sessionStorage.setItem(historyKey,JSON.stringify([id,...getIds().filter(x=>x!==id)].slice(0,100)));}};
  const dial=el('obDial').onclick;
  el('obDial').onclick=async()=>{if(state.selected.telephony!=='exotel'){status('obResult','Select Exotel in Telephony providers before placing a call. Other carriers are preferences only.');return;}await dial();remember();};
  const headers={'X-VOXA-Studio':'1'};
  async function loadHistory(){remember();const list=el('historyList');list.replaceChildren();if(!getIds().length){list.textContent='No outbound calls in this browser session.';return;}
    for(const id of getIds()){
      const row=document.createElement('div');row.className='keyval';const label=document.createElement('span');label.textContent='Loading call…';const button=document.createElement('button');button.className='btn secondary tiny';button.textContent='View conversation';row.append(label,button);list.append(row);
      try{const data=await voxaReq('/api/outbound/calls/'+encodeURIComponent(id),{headers});label.textContent=`${data.campaign||'Campaign'} · ${data.carrier_status||data.state} · ${data.turns||0} turns`;button.onclick=async()=>{if(!el('obToken').value){status('historyDetail','Enter your workspace access code in Outbound calls, then return here.');return;}try{const t=await voxaReq('/api/outbound/calls/'+encodeURIComponent(id)+'/transcript',{headers:{...headers,'X-VOXA-Admin-Token':el('obToken').value}});status('historyDetail',t.available?(t.dialogue||[]).map(x=>`${x.speaker}: ${x.text}`).join('\n'):'No transcript available for this call.');}catch(e){status('historyDetail',e.message);}};}catch(e){label.textContent='Call status unavailable';button.disabled=true;}
    }
  }
  el('historyRefresh').onclick=loadHistory;
  const originalPage=page;
  page=function(id){originalPage(id);if(id==='insights')loadHistory();};
  // Preserve the old refresh/load path, then render the new real campaign summary.
  sync();renderHome();if(location.hash==='#insights')loadHistory();
})();
