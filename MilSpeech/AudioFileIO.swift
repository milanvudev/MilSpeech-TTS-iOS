import AVFoundation
import Foundation

/// Decode any AVAudioFile-readable audio (mp3, m4a, aac, wav, caf…) → mono float32.
enum AudioFileLoader {

    static let maxSeconds: Double = 60.0

    static func loadMono(_ url: URL) throws -> (samples: [Float], sr: Int) {
        let file = try AVAudioFile(forReading: url)
        let fmt = file.processingFormat
        let maxFrames = AVAudioFrameCount(fmt.sampleRate * maxSeconds)
        let frames = AVAudioFrameCount(min(file.length, Int64(maxFrames)))
        guard frames > 0,
              let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: frames) else {
            throw LoadError.empty
        }
        try file.read(into: buf)

        let ch = Int(fmt.channelCount)
        var out = [Float](repeating: 0, count: Int(buf.frameLength))
        if fmt.isInterleaved {
            guard let data = buf.floatChannelData?[0] else { throw LoadError.empty }
            for i in 0..<Int(buf.frameLength) {
                var s: Float = 0
                for c in 0..<ch { s += data[i * ch + c] }
                out[i] = s / Float(ch)
            }
        } else {
            for c in 0..<ch {
                guard let data = buf.floatChannelData?[c] else { continue }
                if c == 0 {
                    for i in 0..<Int(buf.frameLength) { out[i] = data[i] }
                } else {
                    for i in 0..<Int(buf.frameLength) { out[i] += data[i] }
                }
            }
            if ch > 1 {
                for i in 0..<out.count { out[i] /= Float(ch) }
            }
        }
        return (out, Int(fmt.sampleRate))
    }
}

enum LoadError: Error { case empty }

/// 16-bit PCM WAV writer (same format as vieneu-cli test harness).
enum WavWriter {
    static func write(_ samples: [Float], path: String, sampleRate: Int = 48_000) throws {
        var data = Data()
        func u32(_ v: UInt32) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: UInt16) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 2)) }
        let n = samples.count
        data.append("RIFF".data(using: .ascii)!); u32(36 + UInt32(n * 2)); data.append("WAVE".data(using: .ascii)!)
        data.append("fmt ".data(using: .ascii)!); u32(16); u16(1); u16(1); u32(UInt32(sampleRate))
        u32(UInt32(sampleRate * 2)); u16(2); u16(16)
        data.append("data".data(using: .ascii)!); u32(UInt32(n * 2))
        for s in samples {
            let v = max(-1, min(1, s))
            var i16 = Int16(v * 32767)
            data.append(Data(bytes: &i16, count: 2))
        }
        try data.write(to: URL(fileURLWithPath: path))
    }
}
