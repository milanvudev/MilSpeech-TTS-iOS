import Foundation
import Darwin
import VieneuKit

// vieneu-cli — dev harness mirroring the Python baseline.
// Usage:
//   vieneu-cli phonemize "text" [modelDir]
//   vieneu-cli synth "text" out.wav [--voice NAME] [--dir MODELROOT]
//   vieneu-cli bench "text" [--dir MODELROOT]

let args = CommandLine.arguments
let cmd = args.count > 1 ? args[1] : "help"

func findModels() -> URL {
    // default: MilSpeech/Models next to repo root
    let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    let candidate = cwd.appendingPathComponent("MilSpeech/Models")
    if FileManager.default.fileExists(atPath: candidate.path) { return candidate }
    // walk up to find it
    var d = cwd
    for _ in 0..<6 {
        let c = d.appendingPathComponent("MilSpeech/Models")
        if FileManager.default.fileExists(atPath: c.path) { return c }
        d.deleteLastPathComponent()
    }
    return candidate
}

func writeWAV(_ samples: [Float], path: String, sampleRate: Int = 48000) {
    var data = Data()
    func u32(_ v: UInt32) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 4)) }
    func u16(_ v: UInt16) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 2)) }
    let n = samples.count
    let dataSize = UInt32(n * 2)
    data.append("RIFF".data(using: .ascii)!); u32(36 + dataSize); data.append("WAVE".data(using: .ascii)!)
    data.append("fmt ".data(using: .ascii)!); u32(16); u16(1); u16(1); u32(UInt32(sampleRate))
    u32(UInt32(sampleRate * 2)); u16(2); u16(16)
    data.append("data".data(using: .ascii)!); u32(dataSize)
    for s in samples {
        let v = max(-1, min(1, s))
        var i16 = Int16(v * 32767)
        data.append(Data(bytes: &i16, count: 2))
    }
    try! data.write(to: URL(fileURLWithPath: path))
}

func opt(_ name: String) -> String? {
    if let i = args.firstIndex(of: name), i + 1 < args.count { return args[i + 1] }
    return nil
}

do {
    switch cmd {
    case "phonemize":
        let text = args.count > 2 ? args[2] : "Xin chào"
        let dir = findModels()
        let g2p = try SeaG2P(dictPath: dir.appendingPathComponent("sea_g2p.bin").path)
        let pipe = TextPipeline(g2p: g2p)
        let chunks = try pipe.normalizeToChunksV3(text: text)
        for (i, c) in chunks.chunks.enumerated() {
            let ph = try pipe.phonemizeChunk(c)
            print("[\(i)] TEXT: \(c)")
            print("    PH  : \(ph)")
            print("    gap : \(i < chunks.gaps.count ? chunks.gaps[i] : "-")")
        }

    case "synth", "bench":
        let text = args.count > 2 ? args[2] : "Xin chào"
        let out = cmd == "synth" ? (args.count > 3 ? args[3] : "out.wav") : nil
        let dir = findModels()
        let g2p = try SeaG2P(dictPath: dir.appendingPathComponent("sea_g2p.bin").path)
        let pipe = TextPipeline(g2p: g2p)
        let t0 = Date()
        let engine = try VieNeuEngine(
            modelDir: dir.appendingPathComponent("backbone"),
            codecDir: dir.appendingPathComponent("codec"))
        print(String(format: "ENGINE_LOAD %.2fs", Date().timeIntervalSince(t0)))
        fflush(stdout)

        let voices = try VoiceStore.load(url: dir.appendingPathComponent("voices_v3_turbo.json"))
        let voiceName = opt("--voice") ?? voices.defaultName ?? voices.presets.first?.name
        let voice = voices.presets.first { $0.name == voiceName } ?? voices.presets[0]
        print("VOICE: \(voice.name)")
        fflush(stdout)

        let chunks = try pipe.normalizeToChunksV3(text: text)
        print("CHUNKS: \(chunks.chunks.count)")
        fflush(stdout)
        var allWav: [[Float]] = []
        let synthStart = Date()
        for (i, chunk) in chunks.chunks.enumerated() {
            let ph = try pipe.phonemizeChunk(chunk)
            let tc = Date()
            let wav = try engine.infer(phonemes: ph, refCodes: voice.refCodes,
                                       speakerEmb: voice.speakerEmb)
            print(String(format: "chunk %d: %.2fs synth -> %.2fs audio", i,
                         Date().timeIntervalSince(tc), Double(wav.count) / 48000))
            fflush(stdout)
            allWav.append(wav)
        }
        let gaps = TextPipeline.gapsToSilence(chunks.gaps)
        let joined = TextPipeline.joinAudioChunks(allWav, sampleRate: 48000, silencePs: gaps)
        print(String(format: "TOTAL %.2fs for %.2fs audio (RTF %.2f)",
                     Date().timeIntervalSince(synthStart),
                     Double(joined.count) / 48000,
                     Date().timeIntervalSince(synthStart) / (Double(joined.count) / 48000)))
        fflush(stdout)
        if let out { writeWAV(joined, path: out); print("WAV -> \(out)") }
        fflush(stdout)

    default:
        print("commands: phonemize | synth | bench")
    }
} catch {
    print("ERROR: \(error)")
    exit(1)
}
