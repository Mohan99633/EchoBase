# EchoBase UI/UX Research & Design Specifications

## 1. Executive Summary

**EchoBase: Speak to your knowledge.**
EchoBase is an open-source, local-first, cross-platform voice-first Retrieval-Augmented Generation (RAG) system.
This document outlines the design philosophy, interaction patterns, accessibility standards, and visual design system grounded in current conversation-design research from Google, Apple, and Microsoft.

---

## 2. Research References & Human-AI Guidelines

### A. Google Conversation Design Guidelines
* **Principle**: Voice interfaces must emulate natural turn-taking rather than simply translating GUI buttons to speech.
* **Key Takeaways for EchoBase**:
  - Keep spoken outputs concise (1-2 sentences) to reduce cognitive load.
  - Clearly signal listening and processing states without ambiguous delays.
  - Provide an immediate textual transcript of what was understood to build user confidence.

### B. Apple Human Interface Guidelines (Audio & Voice)
* **Principle**: Seamless multi-modal feedback with instant visual reassurance.
* **Key Takeaways for EchoBase**:
  - Micro-interactions for the microphone: subtle breathing in idle state, reactive amplitude waves while listening, and clear visual state transitions.
  - Avoid abrupt layout shifts when generating answers; stream tokens smoothly.

### C. Microsoft Human-AI Interaction & Voice Guidance
* **Principle**: Design for the full lifecycle: onboarding, turn-taking, error recovery, and grounding/trust.
* **Key Takeaways for EchoBase**:
  - Make confidence explicit: Understated `✓ Grounded` badge and expandable citations so users can verify sources without cognitive clutter.
  - Humanized error recovery: Offer clear one-tap retries when microphone permissions are denied or audio is noisy.

---

## 3. Core UX State Machine

The interaction loop is strictly modeled as:

```
[ READY / IDLE ] ──(Tap Mic)──► [ LISTENING ] ──(Audio End / Stop)──► [ PROCESSING / THINKING ]
       ▲                                                                      │
       │                                                                      ▼
 [ CONVERSATION CONTINUITY ] ◄──(Follow-up or Idle)── [ ANSWERING / GROUNDED ]
```

| State | Visual Indicator | Audio / Motion Feedback | User Action Available |
|---|---|---|---|
| **READY** | Calm glowing VoiceOrb with "Tap to speak" | Subtle 4s breathing pulse | Tap Mic, Type Query, Select Language |
| **LISTENING** | Concentric ripples + Audio-Reactive Waveform | Live amplitude visualization | Tap to Finish / Cancel |
| **PROCESSING** | Orbiting spinner + "Thinking..." | Gentle shimmer animation | Cancel request |
| **ANSWERING** | Progressive streaming text + Grounding badge | Token stream / smooth fade-in | Read, Expand Sources, Copy, Speak Again |

---

## 4. Multilingual Dataset Integration (AI4Bharat MSMARCO-XI)

EchoBase natively supports 6 Indic and global languages:
1. **हिन्दी (Hindi - `hi`)**
2. **বাংলা (Bengali - `bn`)**
3. **தமிழ் (Tamil - `ta`)**
4. **తెలుగు (Telugu - `te`)**
5. **मराठी (Marathi - `mr`)**
6. **English (`en`)**

Each language is backed by pre-indexed passages from the **AI4Bharat/MSMARCO-XI** multilingual dataset, covering national heritage, scientific knowledge, geography, and governance.

---

## 5. Visual Identity & Design Tokens

### Color Palette
- **Obsidian Background**: `#080b11` (Deep charcoal space with cool blue undertones)
- **Glass Panel Surface**: `rgba(15, 23, 42, 0.75)` with `backdrop-filter: blur(16px)`
- **Border & Glass Stroke**: `rgba(255, 255, 255, 0.08)`
- **Primary Accent (Cyan)**: `#06b6d4` / `rgb(6, 182, 212)` (Voice active, primary focus)
- **Secondary Accent (Indigo/Violet)**: `#6366f1` / `#8b5cf6` (Gradients and glowing halos)
- **Success / Grounded**: `#10b981` (Grounded badge and source match indicator)
- **Text Primary**: `#f8fafc`
- **Text Secondary**: `#94a3b8`

### Typography
- **Headings & Brand**: `Outfit`, sans-serif (700 / 600 weight)
- **Body & Conversation**: `Inter`, sans-serif (400 / 500 weight, 1.6 line height)
- **Metrics & Code**: `JetBrains Mono`, monospace

---

## 6. Rejected Patterns

1. ❌ **Sci-Fi Gaming HUDs**: Overly dense holographic circular dials and noisy decorative graphs that distract from simple voice queries.
2. ❌ **Wall-of-Text Chatbots**: Long AI monologues that are difficult to digest and unsuited for voice interaction.
3. ❌ **Aggressive Error Popups**: Intrusive modal dialogs when audio is silent; replaced with gentle inline retry prompts.
4. ❌ **Raw Technical Clutter**: Displaying internal pipeline jargon (Qdrant, BM25, RRF) in standard conversation view; kept neatly organized in an expandable "Response details" panel.
