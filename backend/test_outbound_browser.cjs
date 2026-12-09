// Run: node test_outbound_browser.cjs (no real network or calls).
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
(async () => {
 const storage = new Map([['voxaPendingDial','old'],['voxaOutboundAttempt','old-id']]);
 const elements = Object.fromEntries(['obResult','obDial','obStatus','vCampaign','obNumber','obConsent','obToken','obLang'].map(k=>[k,{style:{},value:''}]));
 Object.assign(elements.vCampaign,{value:'demo'}); elements.obNumber.value='+12025550100'; elements.obConsent.checked=true; elements.obToken.value='fixture'; elements.obLang.value='en-IN';
 let carrier='in-progress', submissions=[], next=0;
 const context={document:{getElementById:k=>elements[k]},sessionStorage:{getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},crypto:{randomUUID:()=>`fresh-${++next}`},confirm:()=>true,fetch:async(url,opts)=>{if(opts.method==='POST'){submissions.push(JSON.parse(opts.body));return {ok:true,status:200,json:async()=>({sid:'new-sid',state:'submitted',turns:0})}}return {ok:true,status:200,json:async()=>({sid:'old-sid',state:'submitted',carrier_status:carrier,turns:0})}}};
 vm.runInNewContext(fs.readFileSync('static/outbound.js','utf8'),context);
 await elements.obDial.onclick();assert.equal(submissions.length,0);assert.equal(storage.get('voxaOutboundAttempt'),'old-id');
 carrier='unavailable';await elements.obDial.onclick();assert.equal(submissions.length,0);
 carrier='completed';await elements.obDial.onclick();assert.equal(submissions.length,1);assert.equal(submissions[0].request_id,'fresh-1');
 elements.obConsent.checked=true;carrier='in-progress';await elements.obDial.onclick();assert.equal(submissions.length,1);
 console.log('PASS: active/unknown calls blocked; completed call gets a new UUID.');
})().catch(e=>{console.error(e);process.exitCode=1});
