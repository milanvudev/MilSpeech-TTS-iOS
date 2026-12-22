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
    @Published var clonedVoices: [ClonedVoiceProfile] = []
    @Published var selectedVoice: String = ""
    @Published var progressText = ""
    @Published private(set) var isRecording = false
    @Published private(set) var recordSeconds = 0.0
    @Published private(set) var recordedCount = 0
    @Published var exportedURL: URL?
    @Published var cloneError: String?

    private var engine: VieNeuEngine?
    private var pipeline: TextPipeline?
    private var voicesURL: URL?
    private var cloner: VoiceCloner?
    private var cloneStore: CloneVoiceStore?
    private var recordEngine: AVAudioEngine?
    private var recorded: [Float] = []
    private var recordSampleRate = 48_000.0
    private var recordTimer: Timer?
    private let recordedLock = NSLock()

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

                let store = CloneVoiceStore()
                DispatchQueue.main.async {
                    self.engine = eng
                    self.pipeline = pipe
                    self.voices = voices.presets
                    self.clonedVoices = store.loadAll()
                    self.cloneStore = store
                    self.cloner = try? VoiceCloner(
                        codecDir: models.appendingPathComponent("codec"),
                        speakerEncoderPath: models.appendingPathComponent("speaker_encoder.onnx").path)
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
                let voice = currentVoice(voiceName)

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

    /// Voice lookup shared by speak/export: cloned voices win on name match.
    private func currentVoice(_ name: String) -> (refCodes: [[Int32]]?, speakerEmb: [Float]?) {
        if let c = clonedVoices.first(where: { $0.name == name }) { return (c.refCodes, c.speakerEmb) }
        if let v = voices.first(where: { $0.name == name }) { return (v.refCodes, v.speakerEmb) }
        if let v = voices.first { return (v.refCodes, v.speakerEmb) }
        return (nil, nil)
    }

    // MARK: - File import / export

    /// Enroll a voice from an audio file (mp3/m4a/wav…, up to 60s; the
    /// enroll step trims to the best ~8s like the Python pipeline).
    func importVoiceFile(_ url: URL) {
        guard let cloner else { cloneError = "Model chưa sẵn sàng"; return }
        cloneError = nil
        progressText = "Đang đọc file âm thanh…"
        workQueue.async { [weak self] in
            guard let self else { return }
            // Security scope must cover the whole read — the file lives outside
            // the sandbox, so hold it until loadMono finishes.
            let scoped = url.startAccessingSecurityScopedResource()
            defer { if scoped { url.stopAccessingSecurityScopedResource() } }
            do {
                let (wav, sr) = try AudioFileLoader.loadMono(url)
                let name = url.deletingPathExtension().lastPathComponent
                let prof = try cloner.enroll(wav: wav, sr: sr, name: name)
                try self.cloneStore?.save(prof)
                DispatchQueue.main.async {
                    self.clonedVoices.removeAll { $0.name == prof.name }
                    self.clonedVoices.append(prof)
                    self.clonedVoices.sort { $0.name < $1.name }
                    self.selectedVoice = prof.name
                    self.progressText = ""
                }
            } catch {
                DispatchQueue.main.async {
                    self.cloneError = "Đọc file thất bại: \(error.localizedDescription)"
                    self.progressText = ""
                }
            }
        }
    }

    /// Synthesize the whole text and write a 48kHz WAV to tmp; sets exportedURL.
    func exportSpeech(_ text: String) {
        guard state == .ready, let engine, let pipeline else { return }
        exportedURL = nil
        let voiceName = selectedVoice
        progressText = "Đang xuất file…"
        workQueue.async { [weak self] in
            guard let self else { return }
            do {
                let voice = self.currentVoice(voiceName)
                let chunks = try pipeline.normalizeToChunksV3(text: text)
                let gaps = TextPipeline.gapsToSilence(chunks.gaps)
                var all: [[Float]] = []
                for chunk in chunks.chunks {
                    let ph = try pipeline.phonemizeChunk(chunk)
                    if TextPipeline.isCueOnly(ph) { continue }
                    let wav = try engine.infer(phonemes: ph,
                                               refCodes: voice.refCodes,
                                               speakerEmb: voice.speakerEmb)
                    if !wav.isEmpty { all.append(wav) }
                }
                let joined = TextPipeline.joinAudioChunks(all, sampleRate: 48_000, silencePs: gaps)
                let path = NSTemporaryDirectory() + "milspeech_\(Int(Date().timeIntervalSince1970)).wav"
                try WavWriter.write(joined, path: path)
                DispatchQueue.main.async {
                    self.exportedURL = URL(fileURLWithPath: path)
                    self.progressText = ""
                }
            } catch {
                DispatchQueue.main.async {
                    self.cloneError = "Xuất file thất bại: \(error.localizedDescription)"
                    self.progressText = ""
                }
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

    // MARK: - Voice cloning

    static let maxRecordSeconds: TimeInterval = 8.0

    /// Toggle mic recording (3–8s of clean speech recommended).
    func toggleRecording() {
        if isRecording { stopRecording() } else { startRecording() }
    }

    private func startRecording() {
        cloneError = nil
        AVAudioSession.sharedInstance().requestRecordPermission { [weak self] granted in
            DispatchQueue.main.async {
                guard let self, granted else {
                    self?.cloneError = "Chưa có quyền truy cập micro"
                    return
                }
                self.beginRecording()
            }
        }
    }

    private func beginRecording() {
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playAndRecord, mode: .default,
                                    options: [.defaultToSpeaker, .allowBluetooth])
            try session.setActive(true)

            let eng = AVAudioEngine()
            let input = eng.inputNode
            let fmt = input.outputFormat(forBus: 0)
            recordSampleRate = fmt.sampleRate
            recorded = []
            DispatchQueue.main.async { self.recordedCount = 0 }
            input.installTap(onBus: 0, bufferSize: 4096, format: fmt) { [weak self] buf, _ in
                guard let self, let ch = buf.floatChannelData?[0] else { return }
                let n = Int(buf.frameLength)
                self.recordedLock.lock()
                self.recorded.append(contentsOf: UnsafeBufferPointer(start: ch, count: n))
                self.recordedLock.unlock()
            }
            try eng.start()
            recordEngine = eng
            isRecording = true
            recordSeconds = 0
            recordTimer?.invalidate()
            recordTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
                guard let self else { return }
                self.recordSeconds += 0.25
                if self.recordSeconds >= Self.maxRecordSeconds { self.stopRecording() }
            }
        } catch {
            cloneError = "Không mở được micro: \(error.localizedDescription)"
        }
    }

    private func stopRecording() {
        recordTimer?.invalidate()
        recordTimer = nil
        recordEngine?.inputNode.removeTap(onBus: 0)
        recordEngine?.stop()
        recordEngine = nil
        isRecording = false
        recordedLock.lock(); recordedCount = recorded.count; recordedLock.unlock()
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .default)
    }

    /// Enroll the just-recorded clip as a new cloned voice.
    func enrollClone(name: String) {
        guard let cloner else { cloneError = "Model chưa sẵn sàng"; return }
        recordedLock.lock(); let wav = recorded; recordedLock.unlock()
        guard !wav.isEmpty else { cloneError = "Chưa thu âm"; return }
        let sr = Int(recordSampleRate)
        let trimmed = String(name).trimmingCharacters(in: .whitespacesAndNewlines)
        let voiceName = trimmed.isEmpty ? "Giọng của tôi" : trimmed
        cloneError = nil
        progressText = "Đang tạo giọng…"
        workQueue.async { [weak self] in
            guard let self else { return }
            do {
                let prof = try cloner.enroll(wav: wav, sr: sr, name: voiceName)
                try self.cloneStore?.save(prof)
                DispatchQueue.main.async {
                    self.clonedVoices.removeAll { $0.name == prof.name }
                    self.clonedVoices.append(prof)
                    self.clonedVoices.sort { $0.name < $1.name }
                    self.selectedVoice = prof.name
                    self.progressText = ""
                }
            } catch {
                DispatchQueue.main.async {
                    self.cloneError = "Tạo giọng thất bại: \(error.localizedDescription)"
                    self.progressText = ""
                }
            }
        }
    }

    func deleteClone(_ name: String) {
        cloneStore?.delete(name)
        clonedVoices.removeAll { $0.name == name }
        if selectedVoice == name {
            selectedVoice = voices.first?.name ?? ""
        }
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
