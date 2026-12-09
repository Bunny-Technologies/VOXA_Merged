(() => {
  const el = id => document.getElementById(id);
  const headers = {"X-VOXA-Studio":"1","Content-Type":"application/json"};
  const result = el("obResult");
  const show = data => {
    result.textContent = "Call state: " + data.state + " | completed turns: " + data.turns +
      (data.sid ? " | Exotel SID: " + data.sid : "") +
      (data.carrier_status ? " | carrier: " + data.carrier_status : "");
  };
  const carrierTerminal = new Set(["busy", "no-answer", "failed", "canceled", "completed"]);
  const terminal = call => carrierTerminal.has(call.carrier_status) ||
    (!call.sid && call.state === "rejected");
  const release = () => sessionStorage.removeItem("voxaPendingDial");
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
  el("obDial").onclick = async () => {
    const button = el("obDial");
    button.disabled = true;
    try {
      const campaign = el("vCampaign").value;
      const number = el("obNumber").value.trim();
      if (!campaign || !el("obConsent").checked || !/^\+[1-9]\d{7,14}$/.test(number))
        throw Error("Choose a campaign, enter an international number, and confirm consent.");
      if (!el("obToken").value) throw Error("Enter your operator token.");
      // Resolve the prior submission before minting another UUID. Never retry an
      // uncertain carrier submission automatically, even after browser reload.
      if (sessionStorage.getItem("voxaPendingDial")) {
        const prior = await refresh();
        if (!terminal(prior)) throw Error("Previous call is active or unconfirmed. Check carrier status before dialing again.");
        release();
      }
      if (!confirm("Place a real outbound test call to " + number + "?")) return;
      sessionStorage.setItem("voxaOutboundAttempt", crypto.randomUUID());
      sessionStorage.setItem("voxaPendingDial", "1");
      const response = await fetch("/api/outbound/calls",{method:"POST",
        headers:{...headers,"X-Voxa-Admin-Token":el("obToken").value},
        body:JSON.stringify({request_id:previous(),campaign_id:campaign,number,
          language:el("obLang").value,consent:true})});
      const data=await response.json();
      if ([403, 404, 409, 422].includes(response.status)) release();
      if (!response.ok) throw Error(data.detail || "Check carrier status before retrying.");
      show(data);
      el("obConsent").checked=false;
    } catch(e) { result.textContent=e.message; }
    finally { button.disabled=false; }
  };
  el("obStatus").onclick = async () => {
    try {
      const call = await refresh();
      if (terminal(call)) release();
    } catch(e) { result.textContent=e.message; }
  };
})();
