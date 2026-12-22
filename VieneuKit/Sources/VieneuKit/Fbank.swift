import Foundation
import KnfFBankC

/// Speaker-encoder fbank: kaldi-native-fbank `OnlineFbank` via the
/// `KnfFBank.xcframework` static lib — bit-compatible with the Python
/// `extract_speaker_fbank` (same C++ core, same options).
public enum Fbank {

    public static let sampleRate = 16_000
    public static let nMels = 80
    public static let maxSeconds = 30.0   // speaker encoder clips at 30s

    /// wav (mono float32 @16kHz) → (T, 80) mean-normalized log fbank.
    public static func compute(_ wav: [Float]) -> [[Float]] {
        guard !wav.isEmpty else { return [] }
        // Upper bound on frames: one per shift plus margin.
        let maxFrames = wav.count / 160 + 4
        var out = [Float](repeating: 0, count: maxFrames * nMels)
        var cap = Int32(maxFrames)
        let T = wav.withUnsafeBufferPointer { buf in
            out.withUnsafeMutableBufferPointer { ob in
                knf_fbank_80(buf.baseAddress, Int32(wav.count), ob.baseAddress, &cap)
            }
        }
        guard T > 0 else { return [] }
        let n = Int(T)
        var rows = [[Float]](repeating: [Float](repeating: 0, count: nMels), count: n)
        for t in 0..<n {
            rows[t] = Array(out[t * nMels..<(t + 1) * nMels])
        }
        return rows
    }
}
