window.voxaSpeech = (() => {
  let generation=0, player, objectURL, recorder, timer;
  function stopPlayback() {
    generation++;
    if (player) player.pause();
    if (objectURL) URL.revokeObjectURL(objectURL);
    player=null; objectURL=null;
  }
  async function checked(response) {
    if (!response.ok) throw Error((await response.json()).detail || "Server speech failed.");
    return response;
  }
  async function play(text, language) {
    stopPlayback();
    const current=generation;
    const response=await checked(await fetch("/api/server-speech/speak",{method:"POST",
      headers:{"Content-Type":"application/json","X-VOXA-Studio":"1"},body:JSON.stringify({text,language})}));
    const audio=await response.blob();
    if (generation!==current) return;
    objectURL=URL.createObjectURL(audio);
    player=new Audio(objectURL);
    player.onended=stopPlayback;
    await player.play();
  }
  function bind(send, error) {
    const mic=document.getElementById("micButton");
    mic.onclick=async () => {
      if (recorder?.state==="recording") { recorder.stop(); return; }
      stopPlayback();
      mic.disabled=true;
      let stream;
      try {
        stream=await navigator.mediaDevices.getUserMedia({audio:true});
        recorder=new MediaRecorder(stream);
        const chunks=[];
        recorder.ondataavailable=e=>chunks.push(e.data);
        recorder.onstop=async () => {
          clearTimeout(timer);
          stream.getTracks().forEach(t=>t.stop());
          mic.disabled=true;
          try {
            const form=new FormData();
            const mime=recorder.mimeType.split(";")[0];
            form.append("file",new Blob(chunks,{type:mime}),"speech");
            form.append("language",document.getElementById("testLanguage").value);
            const response=await checked(await fetch("/api/server-speech/listen",{method:"POST",headers:{"X-VOXA-Studio":"1"},body:form}));
            const {text}=await response.json();
            if (!text) throw Error("No speech detected. Record again.");
            await send(text);
          } catch(e) { error(e); }
          finally { mic.disabled=document.getElementById("turnText").disabled; mic.textContent="Start microphone"; }
        };
        recorder.start();
        mic.textContent="Stop and send";
        mic.disabled=false;
        timer=setTimeout(()=>{if (recorder.state==="recording") recorder.stop()},15000);
      } catch(e) { stream?.getTracks().forEach(t=>t.stop()); mic.disabled=false; error(e); }
    };
    document.getElementById("stopVoice").onclick=stopPlayback;
  }
  return {bind,play};
})();
