import Foundation
import VieneuKit

/// Persists user-cloned voices as JSON in Documents/cloned_voices/.
/// Format: {"name": ..., "speaker_emb": [192 floats], "codes": [[16 ints]...]}
final class CloneVoiceStore {
    private let dir: URL

    init() {
        dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("cloned_voices", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    private func file(_ name: String) -> URL {
        let safe = name.replacingOccurrences(of: "/", with: "_")
        return dir.appendingPathComponent(safe + ".json")
    }

    func loadAll() -> [ClonedVoiceProfile] {
        guard let files = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        else { return [] }
        return files.filter { $0.pathExtension == "json" }.compactMap { url in
            guard let data = try? Data(contentsOf: url),
                  let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let name = j["name"] as? String,
                  let emb = (j["speaker_emb"] as? [Double])?.map({ Float($0) }),
                  let codes = (j["codes"] as? [[Double]])?.map({ $0.map { Int32($0) } })
            else { return nil }
            return ClonedVoiceProfile(name: name, speakerEmb: emb, refCodes: codes)
        }.sorted { $0.name < $1.name }
    }

    func save(_ p: ClonedVoiceProfile) throws {
        let j: [String: Any] = [
            "name": p.name,
            "speaker_emb": p.speakerEmb.map { Double($0) },
            "codes": p.refCodes.map { $0.map { Int($0) } },
        ]
        let data = try JSONSerialization.data(withJSONObject: j)
        try data.write(to: file(p.name))
    }

    func delete(_ name: String) {
        try? FileManager.default.removeItem(at: file(name))
    }
}
