import Foundation

/// HF `tokenizers` BPE (ByteLevel) encoder — port of the subset used by
/// vieneu_v3's tokenizer.json (normalizer NFC, Split pre-tokenizer, ByteLevel,
/// 119 merges). Verified against the Python `tokenizers` output.
public final class VieBPE {

    private let vocab: [String: Int]
    private let merges: [[String]]           // rank-ordered pairs
    private let mergeRank: [String: Int]     // "a b" -> rank
    private let addedTokens: [(String, Int)] // (content, id), sorted longest-first
    private let splitRegex: NSRegularExpression

    public init(tokenizerJSONPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: tokenizerJSONPath))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let vocabDict = model["vocab"] as? [String: Int] else {
            throw BPEError.badTokenizer
        }
        vocab = vocabDict

        var mergePairs: [[String]] = []
        if let ms = model["merges"] as? [[String]] {
            mergePairs = ms
        } else if let ms = model["merges"] as? [String] {
            mergePairs = ms.map { $0.split(separator: " ", maxSplits: 1).map(String.init) }
        }
        merges = mergePairs
        var ranks: [String: Int] = [:]
        for (i, p) in mergePairs.enumerated() where p.count == 2 {
            ranks[p[0] + " " + p[1]] = i
        }
        mergeRank = ranks

        var added: [(String, Int)] = []
        if let at = root["added_tokens"] as? [[String: Any]] {
            for t in at {
                if let c = t["content"] as? String, let id = t["id"] as? Int {
                    added.append((c, id))
                }
            }
        }
        addedTokens = added.sorted { $0.0.count > $1.0.count }

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
        let pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        splitRegex = try NSRegularExpression(pattern: pattern)
    }

    /// GPT-2 byte→unicode alphabet.
    private static let byteEncoder: [UInt8: Character] = {
        var bs = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var table: [UInt8: Character] = [:]
        for (b, c) in zip(bs, cs) { table[UInt8(b)] = Character(UnicodeScalar(c)!) }
        return table
    }()

    private func byteChars(_ s: String) -> [Character] {
        var out: [Character] = []
        out.reserveCapacity(s.utf8.count)
        for b in s.utf8 {
            out.append(Self.byteEncoder[b] ?? "?")
        }
        return out
    }

    /// Encode `text` to token ids (no special tokens added).
    public func encode(_ text: String) -> [Int] {
        var ids: [Int] = []
        for segment in extractAdded(text) {
            switch segment {
            case .added(let id):
                ids.append(id)
            case .text(let s):
                ids.append(contentsOf: encodeText(s))
            }
        }
        return ids
    }

    private enum Segment { case added(Int), text(String) }

    /// Split off added tokens (<|...|> specials) before normalization, matching
    /// tokenizers' AddedVocabulary extraction (left-to-right, longest match).
    private func extractAdded(_ text: String) -> [Segment] {
        guard !addedTokens.isEmpty else { return [.text(text)] }
        var out: [Segment] = []
        var i = text.startIndex
        var buf = ""
        func flush() {
            if !buf.isEmpty { out.append(.text(buf)); buf = "" }
        }
        while i < text.endIndex {
            var matched = false
            for (tok, id) in addedTokens {
                if text[i...].hasPrefix(tok) {
                    flush()
                    out.append(.added(id))
                    i = text.index(i, offsetBy: tok.count)
                    matched = true
                    break
                }
            }
            if !matched {
                buf.append(text[i])
                i = text.index(after: i)
            }
        }
        flush()
        return out
    }

    private func encodeText(_ text: String) -> [Int] {
        // Normalizer: NFC
        let normalized = text.precomposedStringWithCanonicalMapping as String
        let ns = normalized as NSString
        let matches = splitRegex.matches(in: normalized, range: NSRange(location: 0, length: ns.length))
        var ids: [Int] = []
        var lastEnd = 0
        for m in matches {
            // Gap between matches is kept as its own pretoken (HF Split keeps
            // unmatched text too when it can't be covered).
            if m.range.location > lastEnd {
                let gap = ns.substring(with: NSRange(location: lastEnd, length: m.range.location - lastEnd))
                ids.append(contentsOf: bpe(byteChars(gap)))
            }
            let piece = ns.substring(with: m.range)
            ids.append(contentsOf: bpe(byteChars(piece)))
            lastEnd = m.range.location + m.range.length
        }
        if lastEnd < ns.length {
            let gap = ns.substring(from: lastEnd)
            ids.append(contentsOf: bpe(byteChars(gap)))
        }
        return ids
    }

    /// BPE-merge one pretoken's byte-char sequence, then map to vocab ids.
    private func bpe(_ chars: [Character]) -> [Int] {
        guard !chars.isEmpty else { return [] }
        var symbols = chars.map { String($0) }
        while symbols.count > 1 {
            var bestRank = Int.max
            var bestIdx = -1
            for i in 0..<(symbols.count - 1) {
                if let r = mergeRank[symbols[i] + " " + symbols[i + 1]], r < bestRank {
                    bestRank = r
                    bestIdx = i
                }
            }
            if bestIdx < 0 { break }
            symbols[bestIdx] = symbols[bestIdx] + symbols[bestIdx + 1]
            symbols.remove(at: bestIdx + 1)
        }
        return symbols.compactMap { vocab[$0] }
    }
}

public enum BPEError: Error {
    case badTokenizer
}
