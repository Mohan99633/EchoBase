/**
 * EchoBase — Speak to your knowledge.
 * Voice-First Conversational Controller & Audio Engine
 */

const LANGUAGE_CONFIGS = {
  as: {
    name: 'অসমীয়া',
    code: 'as-IN',
    subtitle: 'অসম আৰু উত্তৰ-পূব ভাৰতৰ ইতিহাস, সংস্কৃতি আৰু জ্ঞানকোষৰ বিষয়ে সোধক।',
    placeholder: 'EchoBase ৰ লগত কথা পাতক বা ইয়াত লিখক...',
    statusIdle: 'কথা ক\'বলৈ টেপ কৰক',
    statusListening: 'শব্দ গ্ৰহণ কৰা হৈছে...',
    statusThinking: 'উত্তৰ বিচৰা হৈছে...',
    pills: [
      { label: 'অসমৰ ৰাজধানী', query: 'অসমৰ ৰাজধানী কি?' },
      { label: 'কাজিৰঙা ৰাষ্ট্ৰীয় উদ্যান', query: 'কাজিৰঙা ৰাষ্ট্ৰীয় উদ্যান কিহৰ বাবে বিখ্যাত?' },
      { label: 'ব্ৰহ্মপুত্ৰ নদী', query: 'অসমৰ প্ৰধান নদী কোনখন?' },
    ],
  },
  bn: {
    name: 'বাংলা',
    code: 'bn-IN',
    subtitle: 'ভারতীয় ঐতিহ্য, বিজ্ঞান এবং ইতিহাস সম্পর্কে যেকোনো প্রশ্ন জিজ্ঞাসা করুন।',
    placeholder: 'EchoBase-এর সাথে কথা বলুন বা লিখুন...',
    statusIdle: 'কথা বলতে ট্যাপ করুন',
    statusListening: 'শব্দ গ্রহণ করা হচ্ছে...',
    statusThinking: 'উত্তর তৈরি করা হচ্ছে...',
    pills: [
      { label: 'পশ্চিমবঙ্গের রাজধানী', query: 'পশ্চিমবঙ্গের রাজধানী কোনটি?' },
      { label: 'রবীন্দ্রনাথ ঠাকুর', query: 'রবীন্দ্রনাথ ঠাকুর কত সালে নোবেল পুরস্কার পান?' },
      { label: 'তাজমহল', query: 'তাজমহল কে তৈরি করেছিলেন?' },
      { label: 'হিমালয়ের শৃঙ্গ', query: 'হিমালয়ের সর্বোচ্চ শৃঙ্গ কোনটি?' },
    ],
  },
  gu: {
    name: 'ગુજરાતી',
    code: 'gu-IN',
    subtitle: 'ગુજરાતી સંસ્કૃતિ, વિજ્ઞાન અને ભારતીય ઇતિહાસ વિશે પૂછો.',
    placeholder: 'EchoBase સાથે વાત કરો અથવા લખો...',
    statusIdle: 'બોલવા માટે ટેપ કરો',
    statusListening: 'અવાજ સાંભળી રહ્યા છીએ...',
    statusThinking: 'જવાબ શોધી રહ્યા છીએ...',
    pills: [
      { label: 'ગુજરાતની રાજધાની', query: 'ગુજરાતની રાજધાની કઈ છે?' },
      { label: 'સ્ટેચ્યુ ઓફ યુનિટી', query: 'સ્ટેચ્યુ ઓફ યુનિટી ક્યાં આવેલું છે?' },
      { label: 'ગીર રાષ્ટ્રીય ઉદ્યાન', query: 'ગીરનું જંગલ શાના માટે પ્રખ્યાત છે?' },
    ],
  },
  hi: {
    name: 'हिन्दी',
    code: 'hi-IN',
    subtitle: 'भारतीय धरोहर, विज्ञान, और इतिहास पर कोई भी प्रश्न पूछें।',
    placeholder: 'EchoBase से बात करें या यहाँ लिखें...',
    statusIdle: 'बोलने के लिए टैप करें',
    statusListening: 'ध्वनि सुनी जा रही है...',
    statusThinking: 'उत्तर खोजा जा रहा है...',
    pills: [
      { label: 'भारत की राजधानी', query: 'भारत की राजधानी क्या है?' },
      { label: 'ताजमहल का इतिहास', query: 'ताजमहल किसने और क्यों बनवाया था?' },
      { label: 'सूर्य से प्रकाश का समय', query: 'सूर्य से पृथ्वी तक प्रकाश पहुँचने में कितना समय लगता है?' },
      { label: 'हिमालय की ऊँची चोटी', query: 'हिमालय की सबसे ऊँची चोटी कौन सी है?' },
    ],
  },
  kn: {
    name: 'ಕನ್ನಡ',
    code: 'kn-IN',
    subtitle: 'ಕರ್ನಾಟಕದ ಸಂಸ್ಕೃತಿ, ವಿಜ್ಞಾನ ಮತ್ತು ಇತಿಹಾಸದ ಬಗ್ಗೆ ಪ್ರಶ್ನೆಗಳನ್ನು ಕೇಳಿ.',
    placeholder: 'EchoBase ಜೊತೆ ಮಾತನಾಡಿ ಅಥವಾ ಟೈಪ್ ಮಾಡಿ...',
    statusIdle: 'ಮಾತನಾಡಲು ಟ್ಯಾಪ್ ಮಾಡಿ',
    statusListening: 'ಆಲಿಸಲಾಗುತ್ತಿದೆ...',
    statusThinking: 'ಉತ್ತರ ಹುಡುಕಲಾಗುತ್ತಿದೆ...',
    pills: [
      { label: 'ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ', query: 'ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?' },
      { label: 'ಹಂಪಿ ಇತಿಹಾಸ', query: 'ಹಂಪಿ ಯಾವ ನದಿಯ ತೀರದಲ್ಲಿದೆ?' },
      { label: 'ಮೈಸೂರು ಅರಮನೆ', query: 'ಮೈಸೂರು ಅರಮನೆ ಯಾರಿಂದ ನಿರ್ಮಿಸಲ್ಪಟ್ಟಿತು?' },
    ],
  },
  ml: {
    name: 'മലയാളം',
    code: 'ml-IN',
    subtitle: 'കേരള സംസ്കാരം, ശാസ്ത്രം, ചരിത്രം എന്നിവയെക്കുറിച്ച് ചോദിക്കുക.',
    placeholder: 'EchoBase-നോട് സംസാരിക്കുക അല്ലെങ്കിൽ ടൈപ്പ് ചെയ്യുക...',
    statusIdle: 'സംസാരിക്കാൻ ടാപ്പ് ചെയ്യുക',
    statusListening: 'കേൾക്കുന്നു...',
    statusThinking: 'ഉത്തരം കണ്ടെത്തുന്നു...',
    pills: [
      { label: 'കേരളത്തിന്റെ തലസ്ഥാനം', query: 'കേരളത്തിന്റെ തലസ്ഥാനം ഏതാണ്?' },
      { label: 'കഥകളി കലാരൂപം', query: 'കേരളത്തിന്റെ ശാസ്ത്രീയ നൃത്തരൂപം ഏതാണ്?' },
      { label: 'ആനമുടി കൊടുമുടി', query: 'ദക്ഷിണേന്ത്യയിലെ ഏറ്റവും ഉയർന്ന കൊടുമുടി ഏതാണ്?' },
    ],
  },
  mr: {
    name: 'मराठी',
    code: 'mr-IN',
    subtitle: 'भारतीय संस्कृती, विज्ञान आणि इतिहासाबद्दल विचारा.',
    placeholder: 'EchoBase शी बोला किंवा टाईप करा...',
    statusIdle: 'बोलण्यासाठी टॅप करा',
    statusListening: 'ऐकत आहे...',
    statusThinking: 'उत्तर शोधत आहे...',
    pills: [
      { label: 'भारताची राजधानी', query: 'भारताची राजधानी कोणती आहे?' },
      { label: 'ताजमहाल', query: 'ताजमहाल कोणी बांधला?' },
      { label: 'सूर्याचा प्रकाश', query: 'सूर्याचा प्रकाश पृथ्वीपर्यंत पोहोचण्यास किती वेळ लागतो?' },
    ],
  },
  ne: {
    name: 'नेपाली',
    code: 'ne-NP',
    subtitle: 'नेपाली संस्कृति, हिमालय, विज्ञान तथा इतिहासबारे सोध्नुहोस्।',
    placeholder: 'EchoBase सँग बोल्नुहोस् वा यहाँ लेख्नुहोस्...',
    statusIdle: 'बोल्नको लागि ट्याप गर्नुहोस्',
    statusListening: 'सुन्दैछ...',
    statusThinking: 'उत्तर खोजिँदैछ...',
    pills: [
      { label: 'नेपालको राजधानी', query: 'नेपालको राजधानी कुन हो?' },
      { label: 'सगरमाथा शिखर', query: 'विश्वको सर्वोच्च शिखर कुन हो?' },
      { label: 'लुम्बिनी तीर्थ', query: 'गौतम बुद्धको जन्म कहाँ भएको थियो?' },
    ],
  },
  or: {
    name: 'ଓଡ଼ିଆ',
    code: 'or-IN',
    subtitle: 'ଓଡ଼ିଶାର ଐତିହ୍ୟ, ବିଜ୍ଞାନ ଏବଂ ଇତିହାସ ସମ୍ପର୍କରେ ପଚାରନ୍ତୁ।',
    placeholder: 'EchoBase ସହିତ କଥା ହୁଅନ୍ତୁ କିମ୍ବା ଲେଖନ୍ତୁ...',
    statusIdle: 'କହିବା ପାଇଁ ଟ୍ୟାପ୍ କରନ୍ତୁ',
    statusListening: 'ଶୁଣୁଛି...',
    statusThinking: 'ଉତ୍ତର ଖୋଜୁଛି...',
    pills: [
      { label: 'ଓଡ଼ିଶାର ରାଜଧାନୀ', query: 'ଓଡ଼ିଶାର ରାଜଧାନୀ କଣ?' },
      { label: 'କୋଣାର୍କ ମନ୍ଦିର', query: 'କୋଣାର୍କ ସୂର୍ଯ୍ୟ ମନ୍ଦିର କିଏ ନିର୍ମାଣ କରିଥିଲେ?' },
      { label: 'ଚିଲିକା ହ୍ରଦ', query: 'ଭାରତର ସର୍ବବୃହତ ଲୁଣିଆ ହ୍ରଦ କେଉଁଟି?' },
    ],
  },
  pa: {
    name: 'ਪੰਜਾਬੀ',
    code: 'pa-IN',
    subtitle: 'ਪੰਜਾਬੀ ਵਿਰਾਸਤ, ਵਿਗਿਆਨ ਅਤੇ ਇਤਿਹਾਸ ਬਾਰੇ ਕੋਈ ਵੀ ਸਵਾਲ ਪੁੱਛੋ।',
    placeholder: 'EchoBase ਨਾਲ ਗੱਲ ਕਰੋ ਜਾਂ ਇੱਥੇ ਲਿਖੋ...',
    statusIdle: 'ਬੋਲਣ ਲਈ ਟੈਪ ਕਰੋ',
    statusListening: 'ਸੁਣ ਰਿਹਾ ਹੈ...',
    statusThinking: 'ਜਵਾਬ ਲੱਭ ਰਿਹਾ ਹੈ...',
    pills: [
      { label: 'ਪੰਜਾਬ ਦੀ ਰਾਜਧਾਨੀ', query: 'ਪੰਜਾਬ ਦੀ ਰਾਜਧਾਨੀ ਕਿਹੜੀ ਹੈ?' },
      { label: 'ਸ੍ਰੀ ਹਰਿਮੰਦਰ ਸਾਹਿਬ', query: 'ਗੋਲਡਨ ਟੈਂਪਲ ਕਿੱਥੇ ਸਥਿਤ ਹੈ?' },
      { label: 'ਪੰਜ ਦਰਿਆ', query: 'ਪੰਜਾਬ ਦਾ ਕੀ ਅਰਥ ਹੈ?' },
    ],
  },
  sa: {
    name: 'संस्कृतम्',
    code: 'sa-IN',
    subtitle: 'भारतीयसंस्कृतिः, विज्ञानं, इतिहासश्च अधिकृत्य प्रष्टुं शक्नुवन्ति।',
    placeholder: 'EchoBase इत्यनेन सह सम्भाषन्तां लिखन्तु वा...',
    statusIdle: 'वक्तुं स्पृशन्तु',
    statusListening: 'शृणोति...',
    statusThinking: 'उत्तरम् अन्विष्यते...',
    pills: [
      { label: 'भारतस्य राजधानी', query: 'भारतस्य राजधानी का अस्ति?' },
      { label: 'सूर्यप्रकाशसमयः', query: 'सूर्यप्रकाशः पृथिवीं प्राप्तुं कियत् समयं स्वीकरोति?' },
      { label: 'उच्चतमः पर्वतः', query: 'विश्वस्य उच्चतमः पर्वतः कः?' },
    ],
  },
  ta: {
    name: 'தமிழ்',
    code: 'ta-IN',
    subtitle: 'இந்திய கலாச்சாரம், அறிவியல் மற்றும் வரலாறு பற்றி கேளுங்கள்.',
    placeholder: 'EchoBase உடன் பேசவும் அல்லது எழுதவும்...',
    statusIdle: 'பேச தட்டவும்',
    statusListening: 'கேட்கிறது...',
    statusThinking: 'விடை தேடப்படுகிறது...',
    pills: [
      { label: 'இந்தியாவின் தலைநகரம்', query: 'இந்தியாவின் தலைநகரம் எது?' },
      { label: 'தாஜ்மஹால்', query: 'தாஜ்மஹால் யாரால் கட்டப்பட்டது?' },
      { label: 'சூரிய ஒளி நேரம்', query: 'சூரியனிலிருந்து பூமிக்கு ஒளி வர எவ்வளவு நேரம் ஆகும்?' },
    ],
  },
  te: {
    name: 'తెలుగు',
    code: 'te-IN',
    subtitle: 'భారతీయ సంస్కృతి, సైన్స్ మరియు చరిత్ర గురించి అడగండి.',
    placeholder: 'EchoBase తో మాట్లాడండి లేదా టైప్ చేయండి...',
    statusIdle: 'మాట్లాడటానికి నొక్కండి',
    statusListening: 'వింటోంది...',
    statusThinking: 'సమాధానం సిద్ధం అవుతోంది...',
    pills: [
      { label: 'AI అంటే ఏమిటి?', query: 'ఆర్టిఫిషియల్ ఇంటెలిజెన్స్ అంటే ఏమిటి?' },
      { label: 'భారతదేశ రాజధాని', query: 'భారతదేశ రాజధాని ఏమిటి?' },
      { label: 'తాజ్ మహల్', query: 'తాజ్ మహల్ ఎవరు నిర్మించారు?' },
      { label: 'సూర్య కాంతి సమయం', query: 'సూర్యుడి కాంతి భూమికి చేరడానికి ఎంత సమయం పడుతుంది?' },
    ],
  },
  ur: {
    name: 'اردو',
    code: 'ur-IN',
    subtitle: 'ہندوستانی تاریخ، سائنس اور ثقافت کے متعلق کوئی بھی سوال پوچھیں۔',
    placeholder: 'EchoBase سے بات کریں یا یہاں لکھیں...',
    statusIdle: 'بولنے کے لیے ٹیپ کریں',
    statusListening: 'آواز سنی جا رہی ہے...',
    statusThinking: 'جواب تلاش کیا جا رہا ہے...',
    pills: [
      { label: 'ہندوستان کا دارالحکومت', query: 'ہندوستان کا دارالحکومت کیا ہے؟' },
      { label: 'تاج محل کی تاریخ', query: 'تاج محل کس نے بنوایا تھا؟' },
      { label: 'روشنی کی رفتار', query: 'روشنی کی رفتار کتنی ہے؟' },
    ],
  },
  en: {
    name: 'English',
    code: 'en-IN',
    subtitle: 'Ask anything across science, Indian heritage, and world knowledge.',
    placeholder: 'Speak to EchoBase or type here...',
    statusIdle: 'Tap to speak',
    statusListening: 'Listening to your voice...',
    statusThinking: 'Searching knowledge base...',
    pills: [
      { label: 'Capital of India', query: 'What is the capital of India?' },
      { label: 'Taj Mahal History', query: 'Who built the Taj Mahal and why?' },
      { label: 'Speed of Light', query: 'What is the speed of light in vacuum?' },
      { label: 'Photosynthesis', query: 'What are the primary inputs and outputs of photosynthesis?' },
    ],
  },
};

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, char => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[char]);
}

function webLink(value) {
  try {
    const url = new URL(value);
    return ['http:', 'https:'].includes(url.protocol) ? url.href : '';
  } catch {
    return '';
  }
}

class EchoBaseApp {
  constructor() {
    this.state = 'READY';
    this.audioContext = null;
    this.analyser = null;
    this.mediaRecorder = null;
    this.audioChunks = [];
    this.animationFrameId = null;

    this.currentSessionId = null;
    this.activeEntities = [];

    this.initElements();
    this.initEventListeners();
    this.initCanvasWaveform();
    this.updateLanguageUI(this.langSelect.value);
    this.fetchAndRenderSidebarSessions();
  }

  initElements() {
    // Sidebar
    this.sidebar = document.getElementById('appSidebar');
    this.sidebarToggleBtn = document.getElementById('sidebarToggleBtn');
    this.closeSidebarBtn = document.getElementById('closeSidebarBtn');
    this.newChatBtn = document.getElementById('newChatBtn');
    this.recentList = document.getElementById('recentList');

    // Header
    this.langSelect = document.getElementById('languageSelect');
    this.headerLatencyPill = document.getElementById('headerLatencyPill');
    this.headerLatencyText = document.getElementById('headerLatencyText');
    this.datasetManagerBtn = document.getElementById('datasetManagerBtn');
    this.datasetBtnText = document.getElementById('datasetBtnText');

    // Dataset Modal
    this.datasetModal = document.getElementById('datasetModal');
    this.closeDatasetModalBtn = document.getElementById('closeDatasetModalBtn');
    this.modalTotalChunks = document.getElementById('modalTotalChunks');
    this.modalFtsPassages = document.getElementById('modalFtsPassages');
    this.modalStorageMb = document.getElementById('modalStorageMb');
    this.modalTotalLangs = document.getElementById('modalTotalLangs');
    this.ingestLangSelect = document.getElementById('ingestLangSelect');
    this.ingestLimitSelect = document.getElementById('ingestLimitSelect');
    this.startIngestBtn = document.getElementById('startIngestBtn');
    this.ingestProgressContainer = document.getElementById('ingestProgressContainer');
    this.ingestStatusText = document.getElementById('ingestStatusText');
    this.ingestPercentText = document.getElementById('ingestPercentText');
    this.ingestProgressFill = document.getElementById('ingestProgressFill');
    this.ingestLogPreview = document.getElementById('ingestLogPreview');
    this.languageMatrixGrid = document.getElementById('languageMatrixGrid');

    // Benchmark Modal
    this.benchmarkBtn = document.getElementById('benchmarkBtn');
    this.benchmarkModal = document.getElementById('benchmarkModal');
    this.closeBenchmarkModalBtn = document.getElementById('closeBenchmarkModalBtn');
    this.evalMrrVal = document.getElementById('evalMrrVal');
    this.evalRecallVal = document.getElementById('evalRecallVal');
    this.evalNdcgVal = document.getElementById('evalNdcgVal');
    this.evalLatencyVal = document.getElementById('evalLatencyVal');
    this.evalLangSelect = document.getElementById('evalLangSelect');
    this.evalSamplesSelect = document.getElementById('evalSamplesSelect');
    this.startBenchmarkBtn = document.getElementById('startBenchmarkBtn');
    this.evalProgressContainer = document.getElementById('evalProgressContainer');
    this.evalStatusText = document.getElementById('evalStatusText');
    this.evalPercentText = document.getElementById('evalPercentText');
    this.evalProgressFill = document.getElementById('evalProgressFill');
    this.benchmarkStrategyTableBody = document.getElementById('benchmarkStrategyTableBody');
    this.benchmarkLanguageTableBody = document.getElementById('benchmarkLanguageTableBody');

    // Developer Diagnostics Modal
    this.devDiagnosticsBtn = document.getElementById('devDiagnosticsBtn');
    this.devDiagnosticsModal = document.getElementById('devDiagnosticsModal');
    this.closeDiagnosticsModalBtn = document.getElementById('closeDiagnosticsModalBtn');
    this.diagLastLatency = document.getElementById('diagLastLatency');
    this.diagLastConfidence = document.getElementById('diagLastConfidence');
    this.diagLastMode = document.getElementById('diagLastMode');
    this.diagLastLangMatch = document.getElementById('diagLastLangMatch');
    this.diagWaterfallContainer = document.getElementById('diagWaterfallContainer');
    this.lastDiagnostics = null;

    // Hero & Conversation Stages
    this.heroStage = document.getElementById('heroVoiceStage');
    this.heroSubtitle = document.getElementById('heroSubtitle');
    this.conversationStream = document.getElementById('conversationStream');
    this.messagesContainer = document.getElementById('messagesContainer');
    this.activeTopicsList = document.getElementById('activeTopicsList');
    this.clearChatBtn = document.getElementById('clearChatBtn');

    // Central Voice Controls
    this.centralOrb = document.getElementById('centralVoiceOrb');
    this.voiceStatusReadout = document.getElementById('voiceStatusReadout');
    this.waveformCanvas = document.getElementById('waveformCanvas');
    this.promptPillsShelf = document.getElementById('promptPillsShelf');

    // Floating Composer
    this.composerMicBtn = document.getElementById('composerMicBtn');
    this.composerStatus = document.getElementById('composerStatus');
    this.composerForm = document.getElementById('composerForm');
    this.composerInput = document.getElementById('composerInput');
    this.composerSendBtn = document.getElementById('composerSendBtn');

    this.ingestPollInterval = null;
    this.evalPollInterval = null;
  }

  initEventListeners() {
    // Voice Triggers
    this.centralOrb.addEventListener('click', () => this.toggleRecording());
    this.composerMicBtn.addEventListener('click', () => this.toggleRecording());

    // Text Submission
    this.composerForm.addEventListener('submit', (event) => {
      event.preventDefault();
      this.handleTextSubmit();
    });

    // Language Change
    this.langSelect.addEventListener('change', (e) => {
      this.updateLanguageUI(e.target.value);
    });

    // Sidebar & Navigation
    const mobile = window.matchMedia('(max-width: 768px)');
    const syncSidebar = () => {
      const expanded = mobile.matches
        ? this.sidebar.classList.contains('open')
        : !this.sidebar.classList.contains('collapsed');
      this.sidebarToggleBtn.setAttribute('aria-expanded', String(expanded));
    };
    syncSidebar();
    mobile.addEventListener('change', syncSidebar);

    this.sidebarToggleBtn.addEventListener('click', () => {
      this.sidebar.classList.toggle(mobile.matches ? 'open' : 'collapsed');
      syncSidebar();
    });
    this.closeSidebarBtn.addEventListener('click', () => {
      this.sidebar.classList.remove('open');
      if (!mobile.matches) this.sidebar.classList.add('collapsed');
      syncSidebar();
      this.sidebarToggleBtn.focus();
    });

    if (this.newChatBtn) {
      this.newChatBtn.addEventListener('click', () => this.createNewSession());
    }

    if (this.clearChatBtn) {
      this.clearChatBtn.addEventListener('click', () => this.clearCurrentSession());
    }

    // Dataset Manager Modal Events
    if (this.datasetManagerBtn && this.datasetModal) {
      this.datasetManagerBtn.addEventListener('click', () => this.openDatasetModal());
    }
    if (this.closeDatasetModalBtn && this.datasetModal) {
      this.closeDatasetModalBtn.addEventListener('click', () => this.closeDatasetModal());
    }
    if (this.startIngestBtn) {
      this.startIngestBtn.addEventListener('click', () => this.triggerDatasetIngestion());
    }

    // Benchmark Modal Events
    if (this.benchmarkBtn && this.benchmarkModal) {
      this.benchmarkBtn.addEventListener('click', () => this.openBenchmarkModal());
    }
    if (this.closeBenchmarkModalBtn && this.benchmarkModal) {
      this.closeBenchmarkModalBtn.addEventListener('click', () => this.closeBenchmarkModal());
    }
    if (this.startBenchmarkBtn) {
      this.startBenchmarkBtn.addEventListener('click', () => this.triggerBenchmarkRun());
    }

    // Developer Diagnostics Modal Events
    if (this.devDiagnosticsBtn && this.devDiagnosticsModal) {
      this.devDiagnosticsBtn.addEventListener('click', () => this.openDiagnosticsModal());
    }
    if (this.closeDiagnosticsModalBtn && this.devDiagnosticsModal) {
      this.closeDiagnosticsModalBtn.addEventListener('click', () => this.closeDiagnosticsModal());
    }

    // Developer Keyboard Shortcuts (Ctrl+Shift+D for Diagnostics, Ctrl+Shift+B for Benchmarks)
    document.addEventListener('keydown', (e) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'd') {
        e.preventDefault();
        this.openDiagnosticsModal();
      } else if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        this.openBenchmarkModal();
      }
    });

    // Close any open action dropdown when clicking outside
    document.addEventListener('click', (e) => {
      if (!e.target.closest('.action-menu-container')) {
        document.querySelectorAll('.action-dropdown').forEach(d => d.classList.add('hidden'));
      }
    });

  }

  updateLanguageUI(langKey) {
    const config = LANGUAGE_CONFIGS[langKey] || LANGUAGE_CONFIGS.hi;
    this.heroSubtitle.textContent = config.subtitle;
    this.composerInput.placeholder = config.placeholder;
    this.setState(this.state);

    // Render suggestions
    this.promptPillsShelf.innerHTML = '';
    config.pills.forEach((p) => {
      const btn = document.createElement('button');
      btn.className = 'prompt-pill';
      const label = document.createElement('span');
      label.textContent = p.label;
      const arrow = document.createElement('span');
      arrow.className = 'prompt-arrow';
      arrow.setAttribute('aria-hidden', 'true');
      btn.append(label, arrow);
      btn.addEventListener('click', () => {
        this.composerInput.value = p.query;
        this.handleTextSubmit();
      });
      this.promptPillsShelf.appendChild(btn);
    });
  }

  initCanvasWaveform() {
    this.canvasCtx = this.waveformCanvas.getContext('2d');
    this.drawIdleWaveform();
  }

  drawIdleWaveform() {
    const ctx = this.canvasCtx;
    const width = this.waveformCanvas.width;
    const height = this.waveformCanvas.height;

    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = 'rgba(250, 161, 131, 0.32)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();
  }

  async toggleRecording() {
    if (this.state === 'LISTENING') {
      this.stopRecording();
    } else if (this.state === 'READY') {
      await this.startRecording();
    }
  }

  async startRecording() {
    this.recordingLanguage = this.langSelect.value;
    const config = LANGUAGE_CONFIGS[this.recordingLanguage] || LANGUAGE_CONFIGS.en;
    this.liveTranscript = '';
    this.setState('REQUESTING');

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      this.showVoiceError('Microphone unavailable. You can type your question instead.');
      return;
    }

    // Initialize Web Speech Recognition in browser for real-time live sync
    if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
      try {
        const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
        this.recognizer = new SpeechRec();
        this.recognizer.lang = config.code;
        this.recognizer.continuous = true;
        this.recognizer.interimResults = true;

        this.recognizer.onresult = (event) => {
          let text = '';
          for (let i = 0; i < event.results.length; ++i) {
            text += event.results[i][0].transcript;
          }
          this.liveTranscript = text.trim();
          if (this.liveTranscript) this.composerInput.value = this.liveTranscript;
        };
        this.recognizer.onerror = (e) => {
          console.warn('Speech recognition notice:', e);
        };
        this.recognizer.start();
      } catch (e) {
        console.warn('Browser speech recognition not active:', e);
      }
    }

    try {
      this.audioContext = new (window.AudioContext || window.webkitAudioContext)();
      this.analyser = this.audioContext.createAnalyser();
      this.analyser.fftSize = 256;

      const source = this.audioContext.createMediaStreamSource(stream);
      source.connect(this.analyser);

      let options = {};
      if (MediaRecorder.isTypeSupported('audio/webm;codecs=opus')) {
        options = { mimeType: 'audio/webm;codecs=opus' };
      } else if (MediaRecorder.isTypeSupported('audio/webm')) {
        options = { mimeType: 'audio/webm' };
      }

      this.mediaRecorder = new MediaRecorder(stream, options);
      this.audioChunks = [];

      this.mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) this.audioChunks.push(e.data);
      };

      this.mediaRecorder.onstop = () => {
        if (!this.liveTranscript && this.audioChunks.length > 0) {
          this.processAudioBlob();
        } else if (this.liveTranscript) {
          this.setState('READY');
          this.composerInput.focus();
        } else {
          this.showVoiceError('No speech detected. Try again or type your question.');
        }
      };
      this.mediaRecorder.start();

      this.setState('LISTENING');
      this.drawActiveWaveform();
    } catch (err) {
      for (const track of stream.getTracks()) track.stop();
      this.releaseAudio();
      this.showVoiceError('Recording is unavailable in this browser. You can type instead.');
    }
  }

  drawActiveWaveform() {
    if (this.state !== 'LISTENING') return;

    const ctx = this.canvasCtx;
    const width = this.waveformCanvas.width;
    const height = this.waveformCanvas.height;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    const bufferLength = this.analyser.fftSize;
    const dataArray = new Uint8Array(bufferLength);

    let lastDraw = -Infinity;
    const render = (timestamp) => {
      if (this.state !== 'LISTENING') return;
      this.animationFrameId = requestAnimationFrame(render);
      if (timestamp - lastDraw < 30) return;
      lastDraw = timestamp;

      this.analyser.getByteTimeDomainData(dataArray);
      ctx.clearRect(0, 0, width, height);

      ctx.lineWidth = 2.5;
      ctx.strokeStyle = '#ef4444';
      ctx.beginPath();

      const sliceWidth = (width * 1.0) / bufferLength;
      let x = 0;

      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * height) / 2;

        if (i === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
        x += sliceWidth;
      }

      ctx.lineTo(width, height / 2);
      ctx.stroke();
    };

    this.animationFrameId = requestAnimationFrame(render);
  }

  releaseAudio() {
    if (this.recognizer) {
      this.recognizer.onresult = null;
      try { this.recognizer.stop(); } catch {}
      this.recognizer = null;
    }
    if (this.audioContext && this.audioContext.state !== 'closed') {
      this.audioContext.close().catch(() => {});
    }
    this.audioContext = null;
    cancelAnimationFrame(this.animationFrameId);
    this.drawIdleWaveform();
  }

  stopRecording() {
    if (this.mediaRecorder?.state !== 'recording') return;
    this.setState('PROCESSING');
    this.mediaRecorder.stop();
    for (const track of this.mediaRecorder.stream.getTracks()) track.stop();
    this.releaseAudio();
  }

  async processAudioBlob() {
    const config = LANGUAGE_CONFIGS[this.recordingLanguage] || LANGUAGE_CONFIGS.en;
    const recordedMime = (this.mediaRecorder && this.mediaRecorder.mimeType) ? this.mediaRecorder.mimeType : 'audio/webm';
    const blob = new Blob(this.audioChunks, { type: recordedMime });
    const filename = recordedMime.includes('webm') ? 'query.webm' : (recordedMime.includes('ogg') ? 'query.ogg' : 'query.wav');

    const formData = new FormData();
    formData.append('audio', blob, filename);
    formData.append('language_code', config.code);

    try {
      const response = await fetch('/api/v1/voice/transcribe', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) throw new Error('Transcription request failed');
      const { transcript } = await response.json();
      if (!transcript || transcript.includes('No speech detected') || transcript.includes('గుర్తించబడలేదు')) {
        this.showVoiceError('No speech detected. Try again or type your question.');
        return;
      }
      this.composerInput.value = transcript;
      this.setState('READY');
      this.composerInput.focus();
    } catch {
      this.showVoiceError('Transcription unavailable. Try again or type your question.');
    }
  }

  async handleTextSubmit() {
    if (this.composerSendBtn.disabled) return;
    if (this.state === 'LISTENING') this.stopRecording();
    if (this.state !== 'READY') return;

    const query = this.composerInput.value.trim();
    if (!query) return;

    this.composerSendBtn.disabled = true;
    this.composerStatus.textContent = '';
    this.composerInput.value = '';
    this.showConversationStage();
    const loadingCard = this.appendLoadingCard('Thinking...');

    try {
      const response = await fetch('/api/v1/rag/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: query,
          language: this.langSelect.value,
          top_k: 3,
          session_id: this.currentSessionId,
        }),
      });

      if (!response.ok) throw new Error(`Query error: ${response.statusText}`);
      const data = await response.json();

      if (loadingCard.isConnected) this.replaceLoadingWithAnswer(loadingCard, query, data);
    } catch (err) {
      if (loadingCard.isConnected) this.replaceLoadingWithError(loadingCard, err.message);
    } finally {
      this.composerSendBtn.disabled = false;
    }
  }

  showConversationStage() {
    this.heroStage.classList.add('hidden');
    this.conversationStream.classList.remove('hidden');
  }

  resetToEmptyState() {
    if (this.state === 'LISTENING') {
      this.stopRecording();
    }
    this.messagesContainer.innerHTML = '';
    this.conversationStream.classList.add('hidden');
    this.heroStage.classList.remove('hidden');
    if (this.headerLatencyText) this.headerLatencyText.textContent = 'Ready';
    this.updateActiveTopicsUI([]);
  }

  appendLoadingCard(initialText) {
    const card = document.createElement('div');
    card.className = 'message-card assistant';
    card.innerHTML = `
      <div class="message-header">
        <span class="sender-tag">EchoBase</span>
      </div>
      <p class="message-text pending-answer"><span aria-hidden="true"></span>${initialText}</p>
    `;
    this.messagesContainer.appendChild(card);
    card.scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
    return card;
  }

  replaceLoadingWithAnswer(card, userQuery, ragData) {
    if (ragData && ragData.session_id) {
      this.currentSessionId = ragData.session_id;
    }

    // 1. Prepend User message card before assistant
    const isRewritten = ragData.rewritten_query && ragData.rewritten_query.trim().toLowerCase() !== userQuery.trim().toLowerCase();
    const userCard = document.createElement('div');
    userCard.className = 'message-card user';
    userCard.innerHTML = `
      <div class="message-header">
        <span class="sender-tag">You said</span>
      </div>
      <p class="message-text">"${escapeHtml(userQuery)}"</p>
      ${isRewritten ? `
        <div class="context-linked-badge" title="Resolved antecedent entity from conversation context">
          <span>🔄 Context Linked:</span>
          <span>"${escapeHtml(ragData.rewritten_query)}"</span>
        </div>
      ` : ''}
    `;
    this.messagesContainer.insertBefore(userCard, card);

    // 2. Extract Response Metadata
    const lat = ragData.latency || { total_pipeline_ms: 0, met_budget: true };
    const chunks = ragData.retrieved_chunks || [];
    const webSources = ragData.web_sources || [];
    const dec = ragData.retrieval_decision || {};
    const conf = dec.confidence || {};
    const isGrounded = ragData.grounding && ragData.grounding.is_grounded;

    // Build source domains summary (e.g. "Wikipedia · NASA · Britannica" or "3 items")
    const sourceNames = [];
    if (webSources.length > 0) {
      webSources.forEach(ws => {
        let name = ws.title || '';
        if (name.includes('(') && name.includes(')')) {
          name = name.match(/\(([^)]+)\)/)?.[1] || name;
        }
        if (ws.url) {
          try {
            const domain = new URL(ws.url).hostname.replace('www.', '');
            name = domain.split('.')[0];
            name = name.charAt(0).toUpperCase() + name.slice(1);
          } catch(e){}
        }
        if (name && !sourceNames.includes(name)) sourceNames.push(name);
      });
    } else if (chunks.length > 0) {
      chunks.slice(0, 3).forEach((c, idx) => {
        const title = (c.metadata && c.metadata.title) || `Passage ${idx + 1}`;
        if (!sourceNames.includes(title)) sourceNames.push(title);
      });
    }
    const domainSummary = sourceNames.length > 0 ? sourceNames.slice(0, 3).join(' · ') : `${chunks.length}`;
    const hasSources = chunks.length > 0 || webSources.length > 0;

    // Update global diagnostics store
    this.lastDiagnostics = {
      latency: lat,
      confidence: conf,
      decision: dec,
      grounding: ragData.grounding,
      query: userQuery,
      answer: ragData.answer,
    };
    if (this.headerLatencyText) {
      this.headerLatencyText.textContent = `${lat.total_pipeline_ms.toFixed(0)} ms`;
    }

    // 3. Render Clean ChatGPT-style Message Card
    card.innerHTML = `
      <div class="message-header">
        <span class="sender-tag">EchoBase</span>
      </div>
      <div class="message-text answer-text">${escapeHtml(ragData.answer)}</div>
      
      ${isGrounded ? `
        <div class="grounding-status">
          <span class="grounded-tag">✓ Grounded</span>
        </div>
      ` : (dec.status === 'insufficient_evidence' ? `
        <div class="grounding-status">
          <span class="grounded-tag uncertain">Information may be incomplete</span>
        </div>
      ` : '')}

      <div class="message-action-bar">
        ${hasSources ? '<button class="source-toggle-btn" type="button" data-toggle="sources" aria-expanded="false">View sources</button>' : ''}
        <button class="action-icon-btn copy-btn" title="Copy answer" aria-label="Copy">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
            <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
          </svg>
        </button>
        <button class="action-icon-btn thumb-up-btn" title="Good response" aria-label="Good response">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path>
          </svg>
        </button>
        <button class="action-icon-btn thumb-down-btn" title="Bad response" aria-label="Bad response">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h3a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-3"></path>
          </svg>
        </button>
        <button class="action-icon-btn regen-btn" title="Regenerate" aria-label="Regenerate">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="23 4 23 10 17 10"></polyline>
            <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path>
          </svg>
        </button>
        <div class="action-menu-container">
          <button class="action-icon-btn more-btn" title="More options" aria-label="More options">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="1.5"></circle>
              <circle cx="19" cy="12" r="1.5"></circle>
              <circle cx="5" cy="12" r="1.5"></circle>
            </svg>
          </button>
          <div class="action-dropdown hidden">
            <button class="dropdown-item-btn view-diagnostics-item">
              <span>⚙️</span> <span>Developer Diagnostics</span>
            </button>
            <button class="dropdown-item-btn read-aloud-item">
              <span>🔊</span> <span>Read Aloud</span>
            </button>
            <button class="dropdown-item-btn copy-plain-item">
              <span>📋</span> <span>Copy Markdown</span>
            </button>
          </div>
        </div>
      </div>

      ${hasSources ? `
        <div class="sources-drawer hidden">
          <div class="sources-drawer-header">
            <span class="sources-drawer-title">📄 Evidence Sources (${escapeHtml(domainSummary)})</span>
            <button class="sources-drawer-close-btn" title="Close Sources">✕</button>
          </div>
          ${chunks.map((c, i) => {
            const url = webLink(c.metadata?.extra?.url);
            const domain = (c.metadata && c.metadata.extra && c.metadata.extra.domain) || '';
            const isWeb = c.source === 'web' || url.length > 0;
            const title = (c.metadata && c.metadata.title) || (isWeb ? domain : `Knowledge Passage 0${i + 1}`);
            return `
            <div class="source-card ${isWeb ? 'web-source-card' : ''}">
              <div class="source-card-header">
                <span>${isWeb ? '🌐 ' : '📄 '}${escapeHtml(title)}</span>
                ${url ? `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer" class="source-link">🔗 View link</a>` : ''}
              </div>
              <p class="source-card-text">${escapeHtml(c.text)}</p>
            </div>
          `;}).join('')}
        </div>
      ` : ''}

      <!-- Developer Diagnostics Drawer (Hidden by default) -->
      <div class="dev-diagnostics-drawer hidden">
        <div class="dev-diag-header">
          <span class="dev-diag-title">⚙️ Developer Diagnostics</span>
          <button class="dev-diag-close-btn" title="Close Diagnostics">✕</button>
        </div>
        <div class="dev-diag-grid">
          <div class="dev-diag-card">
            <span class="dev-label">Confidence</span>
            <span class="dev-value">${conf.confidence_level || 'HIGH'} (${((conf.confidence_score !== undefined ? conf.confidence_score : 1.0) * 100).toFixed(0)}%)</span>
          </div>
          <div class="dev-diag-card">
            <span class="dev-label">Language Match</span>
            <span class="dev-value">${conf.language_match !== false ? '✓ Exact' : '⚠️ Cross-Lang'}</span>
          </div>
          <div class="dev-diag-card">
            <span class="dev-label">Mode</span>
            <span class="dev-value">${dec.status || 'grounded_local'}</span>
          </div>
          <div class="dev-diag-card">
            <span class="dev-label">Total Latency</span>
            <span class="dev-value highlight">${lat.total_pipeline_ms.toFixed(1)} ms</span>
          </div>
        </div>
        <div class="dev-diag-breakdown">
          <span class="breakdown-pill">Pre: ${(lat.preprocess_ms || 0).toFixed(1)}ms</span>
          <span class="breakdown-pill">FTS5: ${(lat.bm25_retrieval_ms || 0).toFixed(1)}ms</span>
          <span class="breakdown-pill">Dense: ${(lat.dense_retrieval_ms || 0).toFixed(1)}ms</span>
          <span class="breakdown-pill">Rerank: ${(lat.rerank_ms || 0).toFixed(1)}ms</span>
          ${lat.web_search_ms > 0 ? `<span class="breakdown-pill web">Web: ${(lat.web_search_ms || 0).toFixed(1)}ms</span>` : ''}
          <span class="breakdown-pill">LLM: ${((lat.llm_ttft_ms || 0) + (lat.llm_generation_ms || 0)).toFixed(1)}ms</span>
        </div>
        <div class="waterfall-bar-track" title="Latency Waterfall Breakdown">
          <div class="waterfall-segment norm" style="width: ${Math.max(2, Math.min(100, ((lat.preprocess_ms || 0.1) / Math.max(lat.total_pipeline_ms, 1)) * 100))}%;" title="Pre: ${(lat.preprocess_ms || 0).toFixed(1)}ms"></div>
          <div class="waterfall-segment fts" style="width: ${Math.max(2, Math.min(100, ((lat.bm25_retrieval_ms || 0.1) / Math.max(lat.total_pipeline_ms, 1)) * 100))}%;" title="FTS5: ${(lat.bm25_retrieval_ms || 0).toFixed(1)}ms"></div>
          <div class="waterfall-segment dense" style="width: ${Math.max(2, Math.min(100, ((lat.dense_retrieval_ms || 0.1) / Math.max(lat.total_pipeline_ms, 1)) * 100))}%;" title="Dense: ${(lat.dense_retrieval_ms || 0).toFixed(1)}ms"></div>
          <div class="waterfall-segment rerank" style="width: ${Math.max(2, Math.min(100, ((lat.rerank_ms || 0.1) / Math.max(lat.total_pipeline_ms, 1)) * 100))}%;" title="Rerank: ${(lat.rerank_ms || 0).toFixed(1)}ms"></div>
          ${lat.web_search_ms > 0 ? `<div class="waterfall-segment web" style="width: ${Math.max(2, Math.min(100, ((lat.web_search_ms || 0.1) / Math.max(lat.total_pipeline_ms, 1)) * 100))}%; background: #00d2ff;" title="Web: ${(lat.web_search_ms || 0).toFixed(1)}ms"></div>` : ''}
          <div class="waterfall-segment llm" style="width: ${Math.max(2, Math.min(100, ((((lat.llm_ttft_ms || 0) + (lat.llm_generation_ms || 0)) || 0.1) / Math.max(lat.total_pipeline_ms, 1)) * 100))}%;" title="LLM: ${((lat.llm_ttft_ms || 0) + (lat.llm_generation_ms || 0)).toFixed(1)}ms"></div>
        </div>
      </div>
    `;

    // 4. Hook Up Sources Toggle
    const sourcesToggleBtn = card.querySelector('[data-toggle="sources"]');
    const sourcesDrawer = card.querySelector('.sources-drawer');
    const sourcesCloseBtn = card.querySelector('.sources-drawer-close-btn');
    if (sourcesToggleBtn && sourcesDrawer) {
      sourcesToggleBtn.addEventListener('click', () => {
        const isOpen = !sourcesDrawer.classList.toggle('hidden');
        sourcesToggleBtn.setAttribute('aria-expanded', String(isOpen));
      });
    }
    if (sourcesCloseBtn && sourcesDrawer) {
      sourcesCloseBtn.addEventListener('click', () => {
        sourcesDrawer.classList.add('hidden');
        sourcesToggleBtn?.setAttribute('aria-expanded', 'false');
        sourcesToggleBtn?.focus();
      });
    }

    // 5. Hook Up Action Buttons
    const copyBtn = card.querySelector('.copy-btn');
    if (copyBtn) {
      copyBtn.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(ragData.answer || '');
          copyBtn.classList.add('copied');
          copyBtn.innerHTML = `
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
              <polyline points="20 6 9 17 4 12"></polyline>
            </svg>
          `;
          setTimeout(() => {
            copyBtn.classList.remove('copied');
            copyBtn.innerHTML = `
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
              </svg>
            `;
          }, 1500);
        } catch (e) {
          console.warn('Copy failed:', e);
        }
      });
    }

    const thumbUpBtn = card.querySelector('.thumb-up-btn');
    const thumbDownBtn = card.querySelector('.thumb-down-btn');
    if (thumbUpBtn && thumbDownBtn) {
      thumbUpBtn.addEventListener('click', () => {
        thumbUpBtn.classList.toggle('active');
        thumbDownBtn.classList.remove('active');
      });
      thumbDownBtn.addEventListener('click', () => {
        thumbDownBtn.classList.toggle('active');
        thumbUpBtn.classList.remove('active');
      });
    }

    const regenBtn = card.querySelector('.regen-btn');
    if (regenBtn) {
      regenBtn.addEventListener('click', () => {
        this.composerInput.value = userQuery;
        this.handleTextSubmit();
      });
    }

    const moreBtn = card.querySelector('.more-btn');
    const actionDropdown = card.querySelector('.action-dropdown');
    if (moreBtn && actionDropdown) {
      moreBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        document.querySelectorAll('.action-dropdown').forEach(d => {
          if (d !== actionDropdown) d.classList.add('hidden');
        });
        actionDropdown.classList.toggle('hidden');
      });
    }

    const viewDiagItem = card.querySelector('.view-diagnostics-item');
    const devDiagDrawer = card.querySelector('.dev-diagnostics-drawer');
    const devDiagCloseBtn = card.querySelector('.dev-diag-close-btn');
    if (viewDiagItem && devDiagDrawer) {
      viewDiagItem.addEventListener('click', () => {
        devDiagDrawer.classList.toggle('hidden');
        if (actionDropdown) actionDropdown.classList.add('hidden');
      });
    }
    if (devDiagCloseBtn && devDiagDrawer) {
      devDiagCloseBtn.addEventListener('click', () => {
        devDiagDrawer.classList.add('hidden');
      });
    }

    const readAloudItem = card.querySelector('.read-aloud-item');
    if (readAloudItem) {
      readAloudItem.addEventListener('click', () => {
        if (actionDropdown) actionDropdown.classList.add('hidden');
        if ('speechSynthesis' in window) {
          window.speechSynthesis.cancel();
          const cleanText = (ragData.answer || '').replace(/[*_#`~\[\]]/g, '');
          const utterance = new SpeechSynthesisUtterance(cleanText);
          utterance.lang = this.langSelect.value || 'en';
          window.speechSynthesis.speak(utterance);
        }
      });
    }

    const copyPlainItem = card.querySelector('.copy-plain-item');
    if (copyPlainItem) {
      copyPlainItem.addEventListener('click', async () => {
        if (actionDropdown) actionDropdown.classList.add('hidden');
        try {
          await navigator.clipboard.writeText(ragData.answer || '');
        } catch (e) {}
      });
    }

    // 6. Update Active Topics & Refresh Sidebar
    this.updateActiveTopicsFromResponse(userQuery, ragData);
    this.fetchAndRenderSidebarSessions();

    card.scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
  }

  updateActiveTopicsFromResponse(userQuery, ragData) {
    const entity = ragData.rewritten_query || userQuery;
    if (entity) {
      const clean = entity.replace(/[?।!.,'"]/g, '').trim().split(/\s+/).slice(0, 3).join(' ');
      if (clean && !this.activeEntities.includes(clean)) {
        this.activeEntities.push(clean);
        this.activeEntities = this.activeEntities.slice(-4);
      }
    }
    this.updateActiveTopicsUI(this.activeEntities);
  }

  updateActiveTopicsUI(entities) {
    if (!this.activeTopicsList) return;
    this.activeTopicsList.innerHTML = '';
    if (!entities || entities.length === 0) {
      this.activeTopicsList.innerHTML = '<span class="topic-tag">General Knowledge</span>';
      return;
    }
    entities.forEach((ent) => {
      const tag = document.createElement('span');
      tag.className = 'topic-tag';
      tag.textContent = ent;
      this.activeTopicsList.appendChild(tag);
    });
  }

  // ==========================================================================
  // Conversational Sessions Management
  // ==========================================================================

  async fetchAndRenderSidebarSessions() {
    if (!this.recentList) return;
    try {
      const res = await fetch('/api/v1/sessions');
      if (!res.ok) return;
      const sessions = await res.json();

      this.recentList.innerHTML = '';
      if (!sessions || sessions.length === 0) {
        this.recentList.innerHTML = '<p class="recent-empty">No conversations yet</p>';
        return;
      }

      sessions.forEach((sess) => {
        const item = document.createElement('div');
        const isActive = this.currentSessionId === sess.session_id;
        item.className = `recent-item ${isActive ? 'active' : ''}`;
        item.dataset.sessionId = sess.session_id;

        item.innerHTML = `
          <div class="recent-item-main">
            <span class="item-icon">💬</span>
            <span class="item-title" title="${escapeHtml(sess.title)}">${escapeHtml(sess.title)}</span>
          </div>
          <span class="session-turn-pill">${sess.turns_count} turns</span>
          <button class="delete-session-btn" title="Delete conversation" aria-label="Delete Session">✕</button>
        `;

        // Click to load session
        item.querySelector('.recent-item-main').addEventListener('click', () => {
          this.loadSessionHistory(sess.session_id);
        });

        // Delete button
        item.querySelector('.delete-session-btn').addEventListener('click', (e) => {
          e.stopPropagation();
          this.deleteSession(sess.session_id);
        });

        this.recentList.appendChild(item);
      });
    } catch (e) {
      console.warn('Could not fetch sessions:', e);
    }
  }

  async createNewSession() {
    try {
      const res = await fetch('/api/v1/sessions/new', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sliding_window_size: 5 }),
      });
      if (res.ok) {
        const data = await res.json();
        this.currentSessionId = data.session_id;
      }
    } catch (e) {
      this.currentSessionId = `sess_${Date.now()}`;
    }
    this.activeEntities = [];
    this.resetToEmptyState();
    this.fetchAndRenderSidebarSessions();
  }

  async loadSessionHistory(sessionId) {
    try {
      const res = await fetch(`/api/v1/sessions/${sessionId}`);
      if (!res.ok) throw new Error('Session not found');
      const data = await res.json();

      this.currentSessionId = data.session_id;
      this.activeEntities = data.active_entities || [];
      this.showConversationStage();
      this.messagesContainer.innerHTML = '';

      if (!data.turns || data.turns.length === 0) {
        this.resetToEmptyState();
        return;
      }

      data.turns.forEach((turn) => {
        // Render user question
        const userCard = document.createElement('div');
        userCard.className = 'message-card user';
        const isRewritten = turn.rewritten_query && turn.rewritten_query.trim().toLowerCase() !== turn.query.trim().toLowerCase();
        userCard.innerHTML = `
          <div class="message-header">
            <span class="sender-tag">You said</span>
          </div>
          <p class="message-text">"${escapeHtml(turn.query)}"</p>
          ${isRewritten ? `
            <div class="context-linked-badge">
              <span>🔄 Context Linked:</span>
              <span>"${escapeHtml(turn.rewritten_query)}"</span>
            </div>
          ` : ''}
        `;
        this.messagesContainer.appendChild(userCard);

        // Render assistant answer
        if (turn.answer) {
          const card = document.createElement('div');
          card.className = 'message-card assistant';
          card.innerHTML = `
            <div class="message-header">
              <span class="sender-tag">EchoBase</span>
            </div>
            <div class="message-text answer-text">${escapeHtml(turn.answer)}</div>
            <div class="message-action-bar">
              <button class="action-icon-btn copy-btn" title="Copy answer" aria-label="Copy">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                  <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
                </svg>
              </button>
            </div>
          `;
          const copyBtn = card.querySelector('.copy-btn');
          if (copyBtn) {
            copyBtn.addEventListener('click', async () => {
              try {
                await navigator.clipboard.writeText(turn.answer || '');
                copyBtn.classList.add('copied');
                setTimeout(() => copyBtn.classList.remove('copied'), 1500);
              } catch(e){}
            });
          }
          this.messagesContainer.appendChild(card);
        }
      });

      this.updateActiveTopicsUI(this.activeEntities);
      this.fetchAndRenderSidebarSessions();

      const lastCard = this.messagesContainer.lastElementChild;
      if (lastCard) lastCard.scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
    } catch (e) {
      console.error('Error loading session history:', e);
    }
  }

  async clearCurrentSession() {
    if (!this.currentSessionId) {
      this.resetToEmptyState();
      return;
    }
    try {
      await fetch(`/api/v1/sessions/${this.currentSessionId}/clear`, { method: 'POST' });
    } catch (e) {
      console.warn('Error clearing session:', e);
    }
    this.activeEntities = [];
    this.resetToEmptyState();
    this.fetchAndRenderSidebarSessions();
  }

  async deleteSession(sessionId) {
    try {
      await fetch(`/api/v1/sessions/${sessionId}`, { method: 'DELETE' });
      if (this.currentSessionId === sessionId) {
        await this.createNewSession();
      } else {
        this.fetchAndRenderSidebarSessions();
      }
    } catch (e) {
      console.warn('Error deleting session:', e);
    }
  }

  replaceLoadingWithError(card, errorMsg) {
    card.classList.add('failed');
    card.innerHTML = `
      <div class="message-header">
        <span class="sender-tag">Error</span>
      </div>
      <p class="message-text" style="color: #fca5a5;">I couldn't retrieve an answer right now (${escapeHtml(errorMsg)}). Please try again.</p>
    `;
  }

  showVoiceError(message) {
    this.setState('READY');
    this.composerStatus.textContent = message;
    this.composerInput.focus();
  }

  setState(newState) {
    this.state = newState;
    const config = LANGUAGE_CONFIGS[this.langSelect.value] || LANGUAGE_CONFIGS.en;
    const recording = newState === 'LISTENING';
    const busy = newState === 'REQUESTING' || newState === 'PROCESSING';
    for (const control of [this.centralOrb, this.composerMicBtn]) {
      control.classList.toggle('recording', recording);
      control.setAttribute('aria-pressed', String(recording));
      control.setAttribute('aria-label', recording ? 'Stop voice recording' : 'Start voice recording');
      control.disabled = busy;
    }
    this.langSelect.disabled = newState !== 'READY';

    const status = {
      READY: config.statusIdle,
      REQUESTING: 'Waiting for microphone permission…',
      LISTENING: config.statusListening,
      PROCESSING: 'Transcribing speech…',
    }[newState];
    this.voiceStatusReadout.textContent = status;
    this.composerStatus.textContent = this.heroStage.classList.contains('hidden') && newState !== 'READY'
      ? status
      : '';
  }

  // ==========================================================================
  // Dataset Management & Scaling
  // ==========================================================================

  openDatasetModal() {
    if (!this.datasetModal) return;
    this.datasetModal.classList.remove('hidden');
    this.fetchDatasetStats();
  }

  closeDatasetModal() {
    if (!this.datasetModal) return;
    this.datasetModal.classList.add('hidden');
  }

  async fetchDatasetStats() {
    try {
      const res = await fetch('/api/v1/ingest/stats');
      if (!res.ok) return;
      const data = await res.json();

      if (this.modalTotalChunks) this.modalTotalChunks.textContent = data.total_chunks.toLocaleString();
      if (this.modalFtsPassages) this.modalFtsPassages.textContent = data.fts_total_passages.toLocaleString();
      if (this.modalStorageMb) this.modalStorageMb.textContent = `${data.fts_db_size_mb} MB`;
      if (this.datasetBtnText) this.datasetBtnText.textContent = `Dataset (${(data.total_chunks / 1000).toFixed(1)}k+)`;

      this.renderLanguageMatrix(data.languages || {});
    } catch (e) {
      console.warn('Could not fetch dataset stats:', e);
    }
  }

  renderLanguageMatrix(languages) {
    if (!this.languageMatrixGrid) return;
    this.languageMatrixGrid.innerHTML = '';

    const LANG_NAMES = {
      as: 'Assamese', bn: 'Bengali', en: 'English', gu: 'Gujarati',
      hi: 'Hindi', kn: 'Kannada', ml: 'Malayalam', mr: 'Marathi',
      ne: 'Nepali', or: 'Odia', pa: 'Punjabi', sa: 'Sanskrit',
      ta: 'Tamil', te: 'Telugu', ur: 'Urdu'
    };

    Object.entries(languages).forEach(([code, info]) => {
      const card = document.createElement('div');
      card.className = 'lang-stat-card';
      const name = LANG_NAMES[code] || code;
      const chunks = info.chunks || 0;
      const sizeKb = info.file_size_kb || 0;

      card.innerHTML = `
        <div class="lang-card-header">
          <span class="lang-code-tag">${code}</span>
          <span class="lang-name-label">${name}</span>
        </div>
        <span class="lang-chunks-count">${chunks.toLocaleString()} chunks</span>
        <span class="lang-size-label">${sizeKb > 1024 ? (sizeKb / 1024).toFixed(2) + ' MB' : sizeKb.toFixed(0) + ' KB'}</span>
      `;
      this.languageMatrixGrid.appendChild(card);
    });
  }

  async triggerDatasetIngestion() {
    if (!this.startIngestBtn) return;
    const lang = this.ingestLangSelect ? this.ingestLangSelect.value : 'all';
    const limit = this.ingestLimitSelect ? parseInt(this.ingestLimitSelect.value, 10) : 1000;

    const payload = {
      languages: lang === 'all' ? ['all'] : [lang],
      limit_per_lang: limit,
      index_fts: true,
      selected_only: false,
      use_sample: false
    };

    this.startIngestBtn.disabled = true;
    this.startIngestBtn.textContent = '⏳ Starting...';

    if (this.ingestProgressContainer) {
      this.ingestProgressContainer.classList.remove('hidden');
      this.ingestProgressFill.style.width = '0%';
      this.ingestPercentText.textContent = '0%';
      this.ingestStatusText.textContent = 'Contacting HuggingFace datasets...';
    }

    try {
      const res = await fetch('/api/v1/ingest/trigger', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Ingestion failed to start');
      }

      this.startPollingIngestStatus();
    } catch (e) {
      alert(`Ingestion error: ${e.message}`);
      this.startIngestBtn.disabled = false;
      this.startIngestBtn.textContent = '⚡ Start Ingestion';
    }
  }

  startPollingIngestStatus() {
    if (this.ingestPollInterval) clearInterval(this.ingestPollInterval);

    this.ingestPollInterval = setInterval(async () => {
      try {
        const res = await fetch('/api/v1/ingest/status');
        if (!res.ok) return;
        const status = await res.json();

        if (this.ingestProgressFill) this.ingestProgressFill.style.width = `${status.progress_pct}%`;
        if (this.ingestPercentText) this.ingestPercentText.textContent = `${status.progress_pct}%`;

        if (status.is_running) {
          const curLang = status.current_language ? ` (${status.current_language})` : '';
          if (this.ingestStatusText) {
            this.ingestStatusText.textContent = `Ingesting & Indexing${curLang}... ${status.chunks_ingested} chunks`;
          }
          if (this.ingestLogPreview && status.recent_logs && status.recent_logs.length) {
            this.ingestLogPreview.textContent = status.recent_logs[status.recent_logs.length - 1];
          }
        } else {
          clearInterval(this.ingestPollInterval);
          this.ingestPollInterval = null;
          this.startIngestBtn.disabled = false;
          this.startIngestBtn.textContent = '⚡ Start Ingestion';
          if (this.ingestStatusText) {
            this.ingestStatusText.textContent = `✓ Ingestion Completed! Total: ${status.chunks_ingested} chunks`;
          }
          this.fetchDatasetStats();
        }
      } catch (e) {
        console.warn('Status poll error:', e);
      }
    }, 1500);
  }

  // ==========================================================================
  // Retrieval Benchmarking & Evaluation Dashboard
  // ==========================================================================

  openBenchmarkModal() {
    if (!this.benchmarkModal) return;
    this.benchmarkModal.classList.remove('hidden');
    this.fetchBenchmarkResults();
  }

  closeBenchmarkModal() {
    if (!this.benchmarkModal) return;
    this.benchmarkModal.classList.add('hidden');
  }

  async fetchBenchmarkResults() {
    try {
      const res = await fetch('/api/v1/eval/results');
      if (!res.ok) return;
      const data = await res.json();
      this.renderBenchmarkTables(data);
    } catch (e) {
      console.warn('Could not fetch benchmark results:', e);
    }
  }

  renderBenchmarkTables(data) {
    const summary = data.pipeline_summary || {};
    const bestPipe = summary.hybrid_reranked || summary.hybrid_rrf || {};

    if (this.evalMrrVal && bestPipe.mrr_at_k) this.evalMrrVal.textContent = bestPipe.mrr_at_k.toFixed(4);
    if (this.evalRecallVal && bestPipe.recall_at_k) this.evalRecallVal.textContent = bestPipe.recall_at_k.toFixed(4);
    if (this.evalNdcgVal && bestPipe.ndcg_at_k) this.evalNdcgVal.textContent = bestPipe.ndcg_at_k.toFixed(4);
    if (this.evalLatencyVal && bestPipe.p95_latency_ms) this.evalLatencyVal.textContent = `${bestPipe.p95_latency_ms.toFixed(1)} ms`;

    // 1. Strategy Comparison Table
    if (this.benchmarkStrategyTableBody) {
      this.benchmarkStrategyTableBody.innerHTML = '';
      const PIPELINE_LABELS = {
        bm25_only: { name: 'BM25 Only (SQLite FTS5)', tagClass: 'pipe-bm25' },
        dense_only: { name: 'Dense Vector Only (Qdrant)', tagClass: 'pipe-dense' },
        hybrid_rrf: { name: 'Hybrid Fusion (BM25 + Dense RRF)', tagClass: 'pipe-hybrid' },
        hybrid_reranked: { name: 'Hybrid + Cross-Encoder Reranker', tagClass: 'pipe-reranked' },
      };

      Object.entries(summary).forEach(([pipeKey, metrics]) => {
        const tr = document.createElement('tr');
        const info = PIPELINE_LABELS[pipeKey] || { name: pipeKey, tagClass: 'pipe-hybrid' };
        const isBest = pipeKey === 'hybrid_reranked';

        tr.innerHTML = `
          <td><span class="pipe-tag ${info.tagClass}">${info.name}</span></td>
          <td class="${isBest ? 'metric-high' : ''}">${(metrics.mrr_at_k || 0).toFixed(4)}</td>
          <td class="${isBest ? 'metric-high' : ''}">${(metrics.recall_at_k || 0).toFixed(4)}</td>
          <td class="${isBest ? 'metric-high' : ''}">${(metrics.ndcg_at_k || 0).toFixed(4)}</td>
          <td>${(metrics.hit_rate_at_k || 0).toFixed(4)}</td>
          <td>${(metrics.avg_latency_ms || 0).toFixed(1)} ms</td>
          <td>${(metrics.p95_latency_ms || 0).toFixed(1)} ms</td>
        `;
        this.benchmarkStrategyTableBody.appendChild(tr);
      });
    }

    // 2. Language Breakdown Table
    if (this.benchmarkLanguageTableBody) {
      this.benchmarkLanguageTableBody.innerHTML = '';
      const breakdown = data.language_breakdown || {};
      const LANG_NAMES = {
        as: 'Assamese', bn: 'Bengali', en: 'English', gu: 'Gujarati',
        hi: 'Hindi', kn: 'Kannada', ml: 'Malayalam', mr: 'Marathi',
        ne: 'Nepali', or: 'Odia', pa: 'Punjabi', sa: 'Sanskrit',
        ta: 'Tamil', te: 'Telugu', ur: 'Urdu'
      };

      Object.entries(breakdown).forEach(([langCode, pipeMap]) => {
        const metrics = pipeMap.hybrid_reranked || pipeMap.hybrid_rrf || pipeMap.bm25_only;
        if (!metrics) return;
        const tr = document.createElement('tr');
        const langName = LANG_NAMES[langCode] || langCode;

        tr.innerHTML = `
          <td><strong>${langName}</strong> (${langCode})</td>
          <td><span class="pipe-tag pipe-reranked">Hybrid Reranked</span></td>
          <td class="metric-high">${(metrics.mrr_at_k || 0).toFixed(4)}</td>
          <td class="metric-high">${(metrics.recall_at_k || 0).toFixed(4)}</td>
          <td>${(metrics.ndcg_at_k || 0).toFixed(4)}</td>
          <td>${(metrics.hit_rate_at_k || 0).toFixed(4)}</td>
          <td>${(metrics.avg_latency_ms || 0).toFixed(1)} ms</td>
        `;
        this.benchmarkLanguageTableBody.appendChild(tr);
      });
    }
  }

  async triggerBenchmarkRun() {
    if (!this.startBenchmarkBtn) return;
    const langMode = this.evalLangSelect ? this.evalLangSelect.value : 'top6';
    const samples = this.evalSamplesSelect ? parseInt(this.evalSamplesSelect.value, 10) : 25;

    let targetLangs = ['hi', 'en', 'ta', 'te', 'mr', 'bn'];
    if (langMode === 'all') {
      targetLangs = ['as', 'bn', 'en', 'gu', 'hi', 'kn', 'ml', 'mr', 'ne', 'or', 'pa', 'sa', 'ta', 'te', 'ur'];
    } else if (langMode !== 'top6') {
      targetLangs = [langMode];
    }

    const payload = {
      languages: targetLangs,
      samples_per_lang: samples,
      cutoff_k: 10
    };

    this.startBenchmarkBtn.disabled = true;
    this.startBenchmarkBtn.textContent = '⏳ Evaluating...';

    if (this.evalProgressContainer) {
      this.evalProgressContainer.classList.remove('hidden');
      this.evalProgressFill.style.width = '0%';
      this.evalPercentText.textContent = '0%';
      this.evalStatusText.textContent = `Running retrieval evaluation across ${targetLangs.length} languages...`;
    }

    try {
      const res = await fetch('/api/v1/eval/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Benchmark failed to start');
      }

      this.startPollingBenchmarkStatus();
    } catch (e) {
      alert(`Benchmark error: ${e.message}`);
      this.startBenchmarkBtn.disabled = false;
      this.startBenchmarkBtn.textContent = '🚀 Run Live Benchmark';
    }
  }

  startPollingBenchmarkStatus() {
    if (this.evalPollInterval) clearInterval(this.evalPollInterval);

    this.evalPollInterval = setInterval(async () => {
      try {
        const res = await fetch('/api/v1/eval/status');
        if (!res.ok) return;
        const status = await res.json();

        if (status.is_running) {
          if (this.evalProgressFill) this.evalProgressFill.style.width = `${Math.max(15, status.progress_pct)}%`;
          if (this.evalPercentText) this.evalPercentText.textContent = `${Math.max(15, status.progress_pct)}%`;
        } else {
          clearInterval(this.evalPollInterval);
          this.evalPollInterval = null;
          this.startBenchmarkBtn.disabled = false;
          this.startBenchmarkBtn.textContent = '🚀 Run Live Benchmark';
          if (this.evalProgressFill) this.evalProgressFill.style.width = '100%';
          if (this.evalPercentText) this.evalPercentText.textContent = '100%';
          if (this.evalStatusText) this.evalStatusText.textContent = '✓ Evaluation Complete!';
          this.fetchBenchmarkResults();
        }
      } catch (e) {
        console.warn('Benchmark poll error:', e);
      }
    }, 1500);
  }

  openDiagnosticsModal() {
    if (!this.devDiagnosticsModal) return;
    this.devDiagnosticsModal.classList.remove('hidden');
    this.updateDiagnosticsModal();
  }

  closeDiagnosticsModal() {
    if (!this.devDiagnosticsModal) return;
    this.devDiagnosticsModal.classList.add('hidden');
  }

  updateDiagnosticsModal() {
    if (!this.lastDiagnostics) return;
    const { latency, confidence, decision } = this.lastDiagnostics;
    if (this.diagLastLatency) this.diagLastLatency.textContent = `${(latency.total_pipeline_ms || 0).toFixed(1)} ms`;
    if (this.diagLastConfidence) this.diagLastConfidence.textContent = `${confidence.confidence_level || 'HIGH'} (${((confidence.confidence_score !== undefined ? confidence.confidence_score : 1.0) * 100).toFixed(0)}%)`;
    if (this.diagLastMode) this.diagLastMode.textContent = decision.status || 'grounded_local';
    if (this.diagLastLangMatch) this.diagLastLangMatch.textContent = confidence.language_match !== false ? '✓ Exact' : '⚠️ Cross-Lang';

    if (this.diagWaterfallContainer) {
      this.diagWaterfallContainer.innerHTML = `
        <div class="dev-diag-breakdown" style="margin-bottom: 8px;">
          <span class="breakdown-pill">Pre: ${(latency.preprocess_ms || 0).toFixed(1)}ms</span>
          <span class="breakdown-pill">FTS5: ${(latency.bm25_retrieval_ms || 0).toFixed(1)}ms</span>
          <span class="breakdown-pill">Dense: ${(latency.dense_retrieval_ms || 0).toFixed(1)}ms</span>
          <span class="breakdown-pill">Rerank: ${(latency.rerank_ms || 0).toFixed(1)}ms</span>
          ${latency.web_search_ms > 0 ? `<span class="breakdown-pill web">Web: ${(latency.web_search_ms || 0).toFixed(1)}ms</span>` : ''}
          <span class="breakdown-pill">LLM: ${((latency.llm_ttft_ms || 0) + (latency.llm_generation_ms || 0)).toFixed(1)}ms</span>
        </div>
        <div class="waterfall-bar-track" title="Latency Waterfall Breakdown">
          <div class="waterfall-segment norm" style="width: ${Math.max(2, Math.min(100, ((latency.preprocess_ms || 0.1) / Math.max(latency.total_pipeline_ms, 1)) * 100))}%;" title="Pre: ${(latency.preprocess_ms || 0).toFixed(1)}ms"></div>
          <div class="waterfall-segment fts" style="width: ${Math.max(2, Math.min(100, ((latency.bm25_retrieval_ms || 0.1) / Math.max(latency.total_pipeline_ms, 1)) * 100))}%;" title="FTS5: ${(latency.bm25_retrieval_ms || 0).toFixed(1)}ms"></div>
          <div class="waterfall-segment dense" style="width: ${Math.max(2, Math.min(100, ((latency.dense_retrieval_ms || 0.1) / Math.max(latency.total_pipeline_ms, 1)) * 100))}%;" title="Dense: ${(latency.dense_retrieval_ms || 0).toFixed(1)}ms"></div>
          <div class="waterfall-segment rerank" style="width: ${Math.max(2, Math.min(100, ((latency.rerank_ms || 0.1) / Math.max(latency.total_pipeline_ms, 1)) * 100))}%;" title="Rerank: ${(latency.rerank_ms || 0).toFixed(1)}ms"></div>
          ${latency.web_search_ms > 0 ? `<div class="waterfall-segment web" style="width: ${Math.max(2, Math.min(100, ((latency.web_search_ms || 0.1) / Math.max(latency.total_pipeline_ms, 1)) * 100))}%; background: #00d2ff;" title="Web: ${(latency.web_search_ms || 0).toFixed(1)}ms"></div>` : ''}
          <div class="waterfall-segment llm" style="width: ${Math.max(2, Math.min(100, ((((latency.llm_ttft_ms || 0) + (latency.llm_generation_ms || 0)) || 0.1) / Math.max(latency.total_pipeline_ms, 1)) * 100))}%;" title="LLM: ${((latency.llm_ttft_ms || 0) + (latency.llm_generation_ms || 0)).toFixed(1)}ms"></div>
        </div>
      `;
    }
  }
}

// Initialize on DOM load
document.addEventListener('DOMContentLoaded', () => {
  window.echoBase = new EchoBaseApp();
});
