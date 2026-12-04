(() => {
  const el = id => document.getElementById(id);
  const headers = {"X-VOXA-Studio":"1","Content-Type":"application/json"};
  const result = el("obResult");
  const show = data => {
    result.textContent = "Call state: " + data.state + " | completed turns: " + data.turns +
      (data.sid ? " | Exotel SID: " + data.sid : "") +
      (data.carrier_status ? " | carrier: " + data.carrier_status : "");
  };
  const previous = () => sessionStorage.getItem("voxaOutboundAttempt");
  async function refresh() {
    if (!previous()) throw Error("Place a call first.");
    const response = await fetch("/api/outbound/calls/"+previous(),{headers});
    const data = await response.json();
    if (!response.ok) throw Error(data.detail);
    show(data);
    if (data.session && el("obToken").value) {
      const response = await fetch("/api/outbound/calls/"+previous()+"/transcript",
        {headers:{...headers,"X-Voxa-Admin-Token":el("obToken").value}});
      const transcript = await response.json();
      result.style.whiteSpace = "pre-wrap";
      if (response.ok && transcript.available) {
        result.textContent += "\n" + transcript.dialogue.map(t => t.speaker + ": " + t.text).join("\n");
      } else {
        result.textContent += "\n" + (transcript.detail || "Session transcript is no longer in memory.");
      }
    }
    return data;
  }
  el("obStatus").onclick = () => refresh().catch(e => result.textContent=e.message);
  el("obDial").onclick = async () => {
    const button = el("obDial");
    button.disabled = true;
    try {
      const campaign = el("vCampaign").value;
      const number = el("obNumber").value.trim();
      if (!campaign || !el("obConsent").checked || !/^\+[1-9]\d{7,14}$/.test(number))
        throw Error("Choose a campaign, enter an international number, and confirm consent.");
      if (!el("obToken").value) throw Error("Enter your operator token.");
      if (!confirm("Place a real outbound test call to " + number + "?")) return;
      const id = crypto.randomUUID();
      const fingerprint = campaign+"|"+number;
      const retry = sessionStorage.getItem("voxaPendingDial");
      if (retry && retry!==fingerprint) throw Error("Refresh the previous call status before changing recipient.");
      if (!retry) sessionStorage.setItem("voxaOutboundAttempt",id);
      sessionStorage.setItem("voxaPendingDial",fingerprint);
      const response = await fetch("/api/outbound/calls",{method:"POST",
        headers:{...headers,"X-Voxa-Admin-Token":el("obToken").value},
        body:JSON.stringify({request_id:previous(),campaign_id:campaign,number,
          language:el("obLang").value,consent:true})});
      const data=await response.json();
      if (response.status<500 && !response.ok) sessionStorage.removeItem("voxaPendingDial");
      if (!response.ok) throw Error(data.detail || "Check carrier status before retrying.");
      show(data);
      el("obConsent").checked=false;
    } catch(e) { result.textContent=e.message; }
    finally { button.disabled=false; }
  };
  el("obStatus").onclick = async () => {
    try {
      const call = await refresh();
      if (["busy","no-answer","failed","canceled","ended_without_media","conversation_completed","stream_ended","disconnected","media_failed","rejected"].includes(call.state))
        sessionStorage.removeItem("voxaPendingDial");
    } catch(e) { result.textContent=e.message; }
  };
})();
