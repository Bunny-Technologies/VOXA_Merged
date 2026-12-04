(() => {
  const provider = document.getElementById('sampleProvider');
  const model = document.getElementById('sampleModel');
  const language = document.getElementById('sampleLang');
  const phrase = document.getElementById('samplePhrase');
  const play = document.getElementById('playSample');
  const status = document.getElementById('sampleStatus');
  const audio = document.getElementById('sampleAudio');
  const headers = {'X-VOXA-Studio':'1'};
  const samples = {
    'en-IN':'Hello, this is Maya from Bunny Innovations. Is this a good time to talk?',
    'hi-IN':'नमस्ते, मैं माया बोल रही हूँ। क्या अभी बात करने का सही समय है?',
    'te-IN':'నమస్కారం, నేను మాయను. ఇప్పుడు మాట్లాడవచ్చా?',
    'ta-IN':'வணக்கம், நான் மாயா பேசுகிறேன். இப்போது பேசலாமா?',
    'kn-IN':'ನಮಸ್ಕಾರ, ನಾನು ಮಾಯಾ. ಈಗ ಮಾತನಾಡಬಹುದೇ?',
    'ml-IN':'നമസ്കാരം, ഞാൻ മായയാണ്. ഇപ്പോൾ സംസാരിക്കാമോ?',
    'mr-IN':'नमस्कार, मी माया बोलते आहे. आता बोलायला वेळ आहे का?'
  };
  let catalog, url, generation = 0;
  function stop() {
    generation++;
    audio.pause();
    audio.removeAttribute('src');
    audio.load();
    if (url) URL.revokeObjectURL(url);
    url = null;
    status.textContent = '';
    play.disabled = !catalog;
  }
  function fill(select, items) {
    select.replaceChildren(...items.map(value => new Option(value, value)));
  }
  function languages() {
    stop();
    fill(language, catalog[provider.value][model.value]);
    phrase.value = samples[language.value];
  }
  function models() {
    fill(model, Object.keys(catalog[provider.value]));
    languages();
  }
  provider.onchange = models;
  model.onchange = languages;
  language.onchange = () => { stop(); phrase.value = samples[language.value]; };
  document.getElementById('stopSample').onclick = stop;
  play.onclick = async () => {
    stop();
    const current = generation;
    play.disabled = true;
    status.textContent = 'Generating audio…';
    try {
      const r = await fetch('/api/voice-samples', {method:'POST', headers:{...headers,'Content-Type':'application/json'},
        body:JSON.stringify({provider:provider.value,model:model.value,language:language.value,text:phrase.value.trim()})});
      if (!r.ok) throw Error((await r.json()).detail || 'Preview failed.');
      const blob = await r.blob();
      if (current !== generation) return;
      url = URL.createObjectURL(blob);
      audio.src = url;
      status.textContent = provider.value + ' · ' + model.value + ' · ' + language.value;
      await audio.play();
    } catch (e) { if (current === generation) status.textContent = e.message; }
    finally { if (current === generation) play.disabled = false; }
  };
  fetch('/api/voice-samples', {headers}).then(async r => {
    if (!r.ok) throw Error('Open Studio on localhost to load voice models.');
    catalog = await r.json();
    fill(provider, Object.keys(catalog));
    models();
  }).catch(e => status.textContent = e.message);
})();
