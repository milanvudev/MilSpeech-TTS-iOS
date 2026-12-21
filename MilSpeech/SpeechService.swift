import AVFoundation
import Foundation
import VieneuKit

/// Orchestrates chunked VieNeu-TTS synthesis → AVAudioEngine playback.
/// All engine work runs on a serial background queue; audio buffers are
/// scheduled onto AVAudioPlayerNode as soon as each chunk is decoded.
final class SpeechService: ObservableObject {
    enum State: Equatable {
        case idle, loading, ready, speaking, error(String)
    }

    @Published private(set) var state: State = .idle
    @Published var voices: [VoicePreset] = []
    @Published var selectedVoice: String = ""
    @Published var progressText = ""

    private var engine: VieNeuEngine?
    private var pipeline: TextPipeline?
    private var voicesURL: URL?

    private let audioEngine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let workQueue = DispatchQueue(label: "tts.work", qos: .userInitiated)
    private var generation = 0

    private static let sampleRate = 48_000.0

    // MARK: - Prewarm

    /// Call once at app start: configure audio session, load models in background.
    func prewarm() {
        guard state == .idle else { return }
        state = .loading
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .default)
        try? AVAudioSession.sharedInstance().setActive(true)

        workQueue.async { [weak self] in
            guard let self else { return }
            do {
                let models = try self.modelsURL()
                let g2p = try SeaG2P(dictPath: models.appendingPathComponent("sea_g2p.bin").path)
                let eng = try VieNeuEngine(
                    modelDir: models.appendingPathComponent("backbone"),
                    codecDir: models.appendingPathComponent("codec"))
                let voices = try VoiceStore.load(url: models.appendingPathComponent("voices_v3_turbo.json"))
                let pipe = TextPipeline(g2p: g2p)

                self.audioEngine.attach(self.player)
                let format = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                           sampleRate: Self.sampleRate,
                                           channels: 1, interleaved: false)!
                self.audioEngine.connect(self.player, to: self.audioEngine.mainMixerNode, format: format)
                try self.audioEngine.start()
                self.player.play()

                DispatchQueue.main.async {
                    self.engine = eng
                    self.pipeline = pipe
                    self.voices = voices.presets
                    if let d = voices.defaultName { self.selectedVoice = d }
                    else if let f = voices.presets.first { self.selectedVoice = f.name }
                    self.state = .ready
                }
            } catch {
                DispatchQueue.main.async { self.state = .error("\(error)") }
            }
        }
    }

    private func modelsURL() throws -> URL {
        if let u = Bundle.main.url(forResource: "Models", withExtension: nil) { return u }
        // dev fallback: repo layout
        let dev = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // MilSpeech/
            .deletingLastPathComponent()   // repo root
            .appendingPathComponent("MilSpeech/Models")
        if FileManager.default.fileExists(atPath: dev.path) { return dev }
        throw SpeechError.modelsNotFound
    }

    // MARK: - Synthesis

    func speak(_ text: String) {
        guard state == .ready, let engine, let pipeline else { return }
        stop()
        generation += 1
        let gen = generation
        let voiceName = selectedVoice
        state = .speaking

        workQueue.async { [weak self] in
            guard let self else { return }
            do {
                let models = try self.modelsURL()
                let voices = try VoiceStore.load(url: models.appendingPathComponent("voices_v3_turbo.json"))
                let voice = voices.presets.first { $0.name == voiceName } ?? voices.presets[0]

                let chunks = try pipeline.normalizeToChunksV3(text: text)
                let gaps = TextPipeline.gapsToSilence(chunks.gaps)
                var prevWav: [Float]? = nil

                for (i, chunk) in chunks.chunks.enumerated() {
                    if gen != self.generation { return }
                    DispatchQueue.main.async { self.progressText = "Đang đọc \(i + 1)/\(chunks.chunks.count)…" }

                    let phonemes = try pipeline.phonemizeChunk(chunk)
                    if TextPipeline.isCueOnly(phonemes) { continue }
                    let wav = try engine.infer(phonemes: phonemes,
                                               refCodes: voice.refCodes,
                                               speakerEmb: voice.speakerEmb)
                    guard gen == self.generation else { return }
                    guard !wav.isEmpty else { continue }
                    // inter-chunk silence matching joinAudioChunks exactly
                    if let prev = prevWav, i > 0 {
                        let pause = i - 1 < gaps.count ? gaps[i - 1] : 0
                        let pad = TextPipeline.pausePadSamples(prev: prev, next: wav,
                                                               sampleRate: 48_000, pauseS: pause)
                        if pad > 0 { self.schedulePCM([Float](repeating: 0, count: pad)) }
                    }
                    self.schedulePCM(wav)
                    prevWav = wav
                }
                // trailing silence so last buffer isn't cut
                self.scheduleSilence(seconds: 0.35)
                DispatchQueue.main.async {
                    if gen == self.generation { self.state = .ready; self.progressText = "" }
                }
            } catch {
                DispatchQueue.main.async { self.state = .error("\(error)"); self.progressText = "" }
            }
        }
    }

    func stop() {
        generation += 1
        player.stop()
        player.play()
        if state == .speaking { state = .ready }
        progressText = ""
    }

    // MARK: - Audio scheduling (called from work queue)

    private func schedulePCM(_ samples: [Float]) {
        guard !samples.isEmpty else { return }
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                   sampleRate: Self.sampleRate,
                                   channels: 1, interleaved: false)!
        let frames = AVAudioFrameCount(samples.count)
        guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else { return }
        buf.frameLength = frames
        samples.withUnsafeBufferPointer { src in
            if let dst = buf.floatChannelData?[0] {
                dst.update(from: src.baseAddress!, count: samples.count)
            }
        }
        player.scheduleBuffer(buf)
    }

    private func scheduleSilence(seconds: Double) {
        let n = Int(seconds * Self.sampleRate)
        guard n > 0 else { return }
        schedulePCM([Float](repeating: 0, count: n))
    }
}

enum SpeechError: Error {
    case modelsNotFound
}
