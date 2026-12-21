import Foundation

/// Preset voices from voices_v3_turbo.json (speaker_emb + pre-encoded ref codes).
public struct VoicePreset {
    public let name: String
    public let description: String
    public let gender: String
    public let speakerEmb: [Float]
    public let refCodes: [[Int32]]
}

public enum VoiceStore {
    public static func load(url: URL) throws -> (presets: [VoicePreset], defaultName: String?) {
        let data = try Data(contentsOf: url)
        let root = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let presetsDict = root["presets"] as! [String: Any]
        var presets: [VoicePreset] = []
        for (name, v0) in presetsDict {
            guard let v = v0 as? [String: Any],
                  let emb = v["speaker_emb"] as? [Double],
                  let codes = v["codes"] as? [[Double]] else { continue }
            let refCodes = stripEncoderPadFrame(codes.map { $0.map { Int32($0) } })
            presets.append(VoicePreset(
                name: name,
                description: v["description"] as? String ?? "",
                gender: v["gender"] as? String ?? "",
                speakerEmb: emb.map { Float($0) },
                refCodes: refCodes))
        }
        presets.sort { $0.name < $1.name }
        return (presets, root["default_voice"] as? String)
    }

    /// Drop trailing encoder pad frame (codebook-0 == 455), mirrors
    /// `strip_encoder_pad_frame` in core_utils.py.
    static func stripEncoderPadFrame(_ codes: [[Int32]]) -> [[Int32]] {
        guard codes.count > 1, codes.last?[0] == 455 else { return codes }
        return Array(codes.dropLast())
    }
}
