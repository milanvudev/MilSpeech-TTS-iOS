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

func readWAV(_ path: String) -> (samples: [Float], sr: Int) {
    let d = try! Data(contentsOf: URL(fileURLWithPath: path))
    var pos = 12
    var sr = 48000, bits = 16, channels = 1, isFloat = false
    var dataRange: Range<Int>?
    while pos + 8 <= d.count {
        let id = String(data: d[pos..<pos+4], encoding: .ascii) ?? ""
        let sz = Int(d[pos+4..<pos+8].withUnsafeBytes { $0.load(as: UInt32.self).littleEndian })
        if id == "fmt " {
            channels = Int(d[pos+10..<pos+12].withUnsafeBytes { $0.load(as: UInt16.self).littleEndian })
            sr = Int(d[pos+12..<pos+16].withUnsafeBytes { $0.load(as: UInt32.self).littleEndian })
            bits = Int(d[pos+22..<pos+24].withUnsafeBytes { $0.load(as: UInt16.self).littleEndian })
            isFloat = d[pos+20] == 3
        } else if id == "data" {
            dataRange = (pos+8)..<(pos+8+sz)
        }
        pos += 8 + sz + (sz & 1)
    }
    guard let r = dataRange else { return ([], sr) }
    var out = [Float]()
    if isFloat {
        d[r].withUnsafeBytes { b in
            let f = b.bindMemory(to: Float.self)
            for i in stride(from: 0, to: f.count, by: channels) { out.append(f[i]) }
        }
    } else {
        d[r].withUnsafeBytes { b in
            let s = b.bindMemory(to: Int16.self)
            for i in stride(from: 0, to: s.count, by: channels) {
                out.append(Float(s[i]) / 32768.0)
            }
        }
    }
    return (out, sr)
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

    case "fbank":
        // vieneu-cli fbank in.wav out.f32 [--nosr]
        let inPath = args[2], outPath = args[3]
        let (wav, sr) = readWAV(inPath)
        let w16 = args.contains("--nosr") ? wav
            : try AudioResample.resample(wav, from: Double(sr), to: 16000)
        let fb = Fbank.compute(w16)
        var bytes = Data()
        for row in fb { for v in row { var f = v; bytes.append(Data(bytes: &f, count: 4)) } }
        try! bytes.write(to: URL(fileURLWithPath: outPath))
        print("FBANK \(fb.count)x\(fb.first?.count ?? 0) -> \(outPath)")

    case "clone":
        // vieneu-cli clone in.wav outprefix [--dir MODELROOT]
        let inPath = args[2], prefix = args[3]
        let dir = findModels()
        let (wav, sr) = readWAV(inPath)
        let t0 = Date()
        let cloner = try VoiceCloner(
            codecDir: dir.appendingPathComponent("codec"),
            speakerEncoderPath: dir.appendingPathComponent("speaker_encoder.onnx").path)
        let prof = try cloner.enroll(wav: wav, sr: sr)
        print(String(format: "ENROLL %.2fs", Date().timeIntervalSince(t0)))
        // write emb.f32 and codes.i32
        var embD = Data(); for v in prof.speakerEmb { var f = v; embD.append(Data(bytes:&f,count:4)) }
        try! embD.write(to: URL(fileURLWithPath: prefix + ".emb.f32"))
        var cD = Data()
        for row in prof.refCodes { for v in row { var i = v; cD.append(Data(bytes:&i,count:4)) } }
        try! cD.write(to: URL(fileURLWithPath: prefix + ".codes.i32"))
        print("EMB \(prof.speakerEmb.count) CODES \(prof.refCodes.count)x\(prof.refCodes.first?.count ?? 0)")

    case "synthclone":
        // vieneu-cli synthclone "text" in.wav out.wav [--dir MODELROOT]
        let text = args[2], inPath = args[3], outPath = args[4]
        let dir = findModels()
        let g2p = try SeaG2P(dictPath: dir.appendingPathComponent("sea_g2p.bin").path)
        let pipe = TextPipeline(g2p: g2p)
        let (wav, sr) = readWAV(inPath)
        let cloner = try VoiceCloner(
            codecDir: dir.appendingPathComponent("codec"),
            speakerEncoderPath: dir.appendingPathComponent("speaker_encoder.onnx").path)
        let prof = try cloner.enroll(wav: wav, sr: sr)
        let engine = try VieNeuEngine(
            modelDir: dir.appendingPathComponent("backbone"),
            codecDir: dir.appendingPathComponent("codec"))
        let chunks = try pipe.normalizeToChunksV3(text: text)
        var allWav: [[Float]] = []
        for chunk in chunks.chunks {
            let ph = try pipe.phonemizeChunk(chunk)
            allWav.append(try engine.infer(phonemes: ph, refCodes: prof.refCodes,
                                          speakerEmb: prof.speakerEmb))
        }
        let joined = TextPipeline.joinAudioChunks(allWav, sampleRate: 48000,
                                                silencePs: TextPipeline.gapsToSilence(chunks.gaps))
        writeWAV(joined, path: outPath)
        print("CLONE SYNTH -> \(outPath) (\(joined.count/48000)s)")

    default:
        print("commands: phonemize | synth | bench | fbank | clone | synthclone")
    }
} catch {
    print("ERROR: \(error)")
    exit(1)
}
