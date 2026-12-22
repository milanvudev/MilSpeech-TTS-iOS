import Foundation

/// Enrolled voice: speaker x-vector + MOSS codec reference codes.
/// Mirrors `OnnxV3LiteEngine.prepare_reference(denoise=false)`.
public struct ClonedVoiceProfile {
    public var name: String
    public var speakerEmb: [Float]      // (192,)
    public var refCodes: [[Int32]]      // (T, n_vq)
    public init(name: String, speakerEmb: [Float], refCodes: [[Int32]]) {
        self.name = name; self.speakerEmb = speakerEmb; self.refCodes = refCodes
    }
}

/// Voice cloning enrollment: fbank → speaker_encoder ONNX → x-vector;
/// 48kHz pad → codec encode ONNX → ref codes.
public final class VoiceCloner {
    public static let maxRefSeconds = 8.0
    private static let codecSamplesPerFrame = 3840
    private static let encoderPadCode: Int32 = 455

    private let env: ORT.Env
    private let sessSpeaker: ORT.Session
    private let sessCodecEnc: ORT.Session

    /// - codecDir: directory containing moss_audio_tokenizer_encode.{onnx,data}
    /// - speakerEncoderPath: path to speaker_encoder.onnx
    public init(codecDir: URL, speakerEncoderPath: String, threads: Int32 = 0) throws {
        env = try ORT.Env()
        sessSpeaker = try ORT.Session(env: env, modelPath: speakerEncoderPath,
                                       intraOpThreads: threads)
        sessCodecEnc = try ORT.Session(env: env,
            modelPath: codecDir.appendingPathComponent("moss_audio_tokenizer_encode.onnx").path,
            intraOpThreads: threads)
    }

    /// `wav`: mono float32 @ `sr`. Returns emb + codes for `VieNeuEngine.infer`.
    public func enroll(wav: [Float], sr: Int, name: String = "custom") throws -> ClonedVoiceProfile {
        var w = wav
        let cap = Int(Self.maxRefSeconds * Double(sr))
        if w.count > cap { w = Array(w.prefix(cap)) }
        guard w.count > 400 else {   // one 25ms fbank frame minimum
            throw ClonerError.tooShort
        }

        // speaker embedding: resample → 16k → fbank → speaker_encoder ONNX
        let w16 = try AudioResample.resample(w, from: Double(sr), to: Double(Fbank.sampleRate))
        let feats = Fbank.compute(w16)               // (T, 80)
        guard !feats.isEmpty else { throw ClonerError.tooShort }
        let T = feats.count
        var flat = [Float](repeating: 0, count: T * Fbank.nMels)
        for t in 0..<T { for m in 0..<Fbank.nMels { flat[t * Fbank.nMels + m] = feats[t][m] } }

        let spkOut = try sessSpeaker.run([
            "input": .tensor(.float(flat), shape: [1, Int64(T), Int64(Fbank.nMels)]),
        ])
        let emb = try spkOut["output"]!.floats()      // (1,192) flat
        let speakerEmb = Array(emb.prefix(192))

        // ── reference codes: resample → 48k → pad → stereo → codec encode
        var w48 = try AudioResample.resample(w, from: Double(sr), to: Double(VieNeuEngine.sampleRate))
        // pad_to_codec_frame
        let rem = w48.count % Self.codecSamplesPerFrame
        if rem != 0 { w48.append(contentsOf: [Float](repeating: 0, count: Self.codecSamplesPerFrame - rem)) }
        let nFrames = w48.count / Self.codecSamplesPerFrame
        // stereo duplicate (1, 2, n)
        var stereo = [Float](repeating: 0, count: 2 * w48.count)
        for i in 0..<w48.count {
            stereo[i] = w48[i]
            stereo[w48.count + i] = w48[i]
        }
        let encOut = try sessCodecEnc.run([
            "waveform": .tensor(.float(stereo), shape: [1, 2, Int64(w48.count)]),
            "input_lengths": .tensor(.int32([Int32(w48.count)]), shape: [1]),
        ])
        let codesVal = try encOut["audio_codes"]!.int32s()   // (1, codeLen, 16) flat
        let codeLen = Int(encOut["audio_codes"]!.shape[1])
        var rows = [[Int32]](repeating: [Int32](repeating: 0, count: 16), count: min(nFrames, codeLen))
        for t in 0..<rows.count {
            for c in 0..<16 { rows[t][c] = codesVal[t * 16 + c] }
        }
        rows = VoiceStore.stripEncoderPadFrame(rows)
        return ClonedVoiceProfile(name: name, speakerEmb: speakerEmb, refCodes: rows)
    }
}

public enum ClonerError: Error {
    case tooShort
}
