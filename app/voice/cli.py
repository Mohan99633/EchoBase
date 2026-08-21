"""EchoBase Voice RAG CLI & Audio Transcription Benchmark Tool."""

import argparse
import asyncio
import sys
from pathlib import Path

# Ensure UTF-8 stdout encoding for Indic characters on Windows
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app.core.config import get_settings
from app.voice.audio import AudioProcessor
from app.voice.service import VoiceRAGService
from app.voice.stt import MockSTTEngine, SarvamSTTEngine


async def run_voice_cli(args):
    settings = get_settings()

    # Obtain audio bytes
    if args.test_sample or not args.audio_path:
        print("Synthesizing 1.5s 16kHz test audio sample...")
        audio_bytes = AudioProcessor.create_dummy_wav(duration_s=1.5)
    else:
        path = Path(args.audio_path)
        if not path.exists():
            print(f"Error: File not found at {path}")
            return
        audio_bytes = path.read_bytes()

    stt_engine = (
        MockSTTEngine(default_transcript=args.mock_transcript)
        if args.use_mock or not settings.SARVAM_API_KEY
        else SarvamSTTEngine()
    )

    voice_svc = VoiceRAGService(stt_engine=stt_engine)
    # Warmup store
    if hasattr(voice_svc.orchestrator.retrieval_service.retriever.vector_store, "_get_client"):
        voice_svc.orchestrator.retrieval_service.retriever.vector_store._get_client()

    print("\n=======================================================")
    print("  EchoBase Voice RAG & Sarvam STT Pipeline")
    print(f"  Language Code: {args.language_code}")
    print(f"  STT Provider:  {'MockSTT' if isinstance(stt_engine, MockSTTEngine) else 'Sarvam AI (saaras:v1)'}")
    print(f"  Audio Duration: {AudioProcessor.calculate_duration_ms(audio_bytes):.1f} ms")
    print("=======================================================\n")

    if args.transcribe_only:
        transcription = await stt_engine.transcribe(audio_bytes, language_code=args.language_code)
        print(f"STT Transcript: {transcription.transcript}")
        print(f"STT Latency:    {transcription.duration_ms:.2f} ms")
        print(f"Confidence:     {transcription.confidence:.2f}")
    else:
        voice_resp = await voice_svc.process_voice_query(
            audio_bytes=audio_bytes,
            language_code=args.language_code,
            top_k=args.top_k,
        )
        print(f"1. Transcribed Voice Query: '{voice_resp.transcript}'")
        print(f"2. RAG Answer:              {voice_resp.rag_response.answer}\n")

        lat = voice_resp.rag_response.latency
        print("--- Sub-200ms Voice Pipeline Latency Breakdown ---")
        print(f"  Sarvam STT:             {lat.stt_ms:.3f} ms (Budget: 40ms)")
        print(f"  Preprocess:             {lat.preprocess_ms:.3f} ms")
        print(f"  Dense Retrieval:        {lat.dense_retrieval_ms:.3f} ms")
        print(f"  BM25 Retrieval:         {lat.bm25_retrieval_ms:.3f} ms")
        print(f"  Cross-Encoder Rerank:   {lat.rerank_ms:.3f} ms")
        print(f"  LLM TTFT:               {lat.llm_ttft_ms:.3f} ms")
        print(f"  LLM Generation:         {lat.llm_generation_ms:.3f} ms")
        print(f"  Guardrails / Grounding: {lat.guardrails_ms:.3f} ms")
        print("  -------------------------------------------------")
        print(f"  Total Voice Pipeline:   {lat.total_pipeline_ms:.3f} ms")
        print(f"  Met Sub-200ms Budget:   {lat.met_budget}")


def main():
    parser = argparse.ArgumentParser(description="EchoBase Voice RAG CLI")
    parser.add_argument("--audio-path", "-a", type=str, default=None, help="Path to input WAV audio file")
    parser.add_argument("--language-code", "-l", type=str, default="hi-IN", help="Sarvam Indic language code")
    parser.add_argument("--top-k", "-k", type=int, default=3, help="Top-k context chunks")
    parser.add_argument("--mock-transcript", type=str, default="भारत की राजधानी क्या है?", help="Mock transcript string")
    parser.add_argument("--use-mock", action="store_true", help="Use MockSTTEngine")
    parser.add_argument("--test-sample", action="store_true", help="Generate synthetic test audio")
    parser.add_argument("--transcribe-only", action="store_true", help="Only run STT transcription step")

    args = parser.parse_args()
    asyncio.run(run_voice_cli(args))


if __name__ == "__main__":
    main()
