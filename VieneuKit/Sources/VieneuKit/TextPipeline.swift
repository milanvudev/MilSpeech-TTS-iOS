import Foundation

/// Port of vieneu_utils.phonemize_text + core_utils chunking/silence/babble
/// logic, driven by the sea-g2p C ABI. Keeps chunk boundaries, gap classes and
/// phoneme strings identical to the Python pipeline.
public struct TextPipeline {
    private let g2p: SeaG2P

    public init(g2p: SeaG2P) { self.g2p = g2p }

    // MARK: - Constants (mirrors core_utils.py / phonemize_text.py)

    private static let connWords: Set<String> = [
        "và", "nhưng", "hoặc", "song", "rồi", "nên", "vì", "nếu", "khi", "để", "do", "bởi",
    ]
    private static let connPairs: Set<String> = [
        "sau khi", "trước khi", "trong khi", "mỗi khi", "đến khi", "tới khi",
        "cho nên", "cho đến", "bởi vì", "nếu như", "tuy nhiên", "thế nhưng",
        "vì vậy", "vì thế", "do đó", "sau đó",
    ]
    private static let connStrip = CharacterSet(charactersIn: "\"'“”‘’()[]«»…")
    private static let numberWords: Set<String> = [
        "không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm", "sáu", "bảy",
        "tám", "chín", "mười", "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "tỉ",
        "linh", "lẻ", "phẩy", "chấm",
    ]
    static let gapSilence: [String: Double] = ["para": 0.70, "sentence": 0.50, "minor": 0.30]
    static let maxFramesPerPhone = 2.0
    static let frameCapSlack = 24
    static let singleWordMaxFrames = 13
    static let syllableCapPerExtra = 5
    static let syllableCapMaxSyl = 4
    static let singleWordMaxPhones = 24
    static let babbleMaxSyllables = 3
    static let babbleMaxRetries = 2
    static let burstThreshDB: Float = -18.0
    static let burstMinGapMs = 60
    static let burstMinMs = 30
    static let framesPerSec = 12.5

    private static let ipaVowels = Set("aeiouyæɐɑɒɔəɘɛɜɤɯɵøœʉʊʌɪɨɚɝᵻᵿ")
    private static let frameMarkup = try! NSRegularExpression(pattern: "<\\|emotion_\\d+\\|>|</?en>")
    private static let emotionToken = try! NSRegularExpression(pattern: "<\\|emotion_\\d+\\|>")
    private static let emotionSplit = try! NSRegularExpression(pattern: "(\\[[^\\]]+\\]|<\\|emotion_\\d+\\|>)")
    private static let tokenKeepEn = try! NSRegularExpression(pattern: "<en>.*?</en>|\\S+", options: [.caseInsensitive, .dotMatchesLineSeparators])
    private static let minorPunct = try! NSRegularExpression(pattern: "(?<=[\\,\\;\\:\\-\\–\\—])\\s+")
    private static let newlineSplit = try! NSRegularExpression(pattern: "[\\r\\n]+")

    // MARK: - Sentence splitting (quote-aware)

    private static let openToClose: [Character: Character] = [
        "(": ")", "[": "]", "{": "}",
        "“": "”", "‘": "’", "«": "»", "‹": "›", "「": "」", "『": "』",
    ]
    private static let sentEndChars: Set<Character> = [".", "!", "?", "…"]
    private static let symmetricQuote: Character = "\""
    private static let trailingClose: Set<Character> = Set(openToClose.values).union(["\"", "'", "’", "”"])

    /// Port of `_scan_sentences` + `split_into_sentences`.
    public static func splitIntoSentences(_ text: String) -> [String] {
        if text.isEmpty { return [] }
        var (sentences, balanced) = scanSentences(text, quoteAware: true)
        if !balanced { (sentences, _) = scanSentences(text, quoteAware: false) }
        return sentences
    }

    private static func scanSentences(_ text: String, quoteAware: Bool) -> ([String], Bool) {
        let chars = Array(text)
        var sentences: [String] = []
        let n = chars.count
        var start = 0, i = 0, depth = 0, inQuote = false

        func isSpace(_ c: Character) -> Bool { c.isWhitespace }

        while i < n {
            let ch = chars[i]
            if quoteAware && ch == symmetricQuote {
                inQuote.toggle()
            } else if quoteAware && openToClose[ch] != nil {
                depth += 1
            } else if quoteAware && Set(openToClose.values).contains(ch) {
                if depth > 0 { depth -= 1 }
            } else if sentEndChars.contains(ch) && depth == 0 && !inQuote {
                var j = i + 1
                while j < n && sentEndChars.contains(chars[j]) { j += 1 }
                while j < n && trailingClose.contains(chars[j]) { j += 1 }
                if j >= n || isSpace(chars[j]) {
                    sentences.append(String(chars[start..<j]))
                    start = j; i = j
                    continue
                }
                i = j
                continue
            }
            i += 1
        }
        if start < n { sentences.append(String(chars[start..<n])) }
        let trimmed = sentences.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        return (trimmed, depth == 0 && !inQuote)
    }

    // MARK: - Chunk packing (port of pack_sentences_into_chunks & helpers)

    private static func connKey(_ token: String) -> String {
        var t = token
        while let last = t.last, connStrip.contains(last.unicodeScalars.first!) { t.removeLast() }
        while let first = t.first, connStrip.contains(first.unicodeScalars.first!) { t.removeFirst() }
        return t.lowercased()
    }

    private static func isNumberWord(_ token: String) -> Bool {
        let k = connKey(token)
        return numberWords.contains(k) || k.allSatisfy { $0.isNumber } && !k.isEmpty
    }

    private static func spanLen(_ words: [String], _ start: Int, _ end: Int) -> Int {
        guard end > start else { return 0 }
        return words[start..<end].reduce(0) { $0 + $1.count } + (end - start - 1)
    }

    private static func fits(_ curLen: Int, _ addLen: Int, _ maxChars: Int) -> Bool {
        let total = curLen > 0 ? curLen + 1 + addLen : addLen
        let slack = min(15, maxChars / 8)
        return total <= maxChars || (addLen <= slack && total <= maxChars + slack)
    }

    private static func tailSlack(_ maxChars: Int) -> Int { min(15, maxChars / 8) }

    private static func tokenizeKeepEn(_ s: String) -> [String] {
        let ns = s as NSString
        return tokenKeepEn.matches(in: s, range: NSRange(location: 0, length: ns.length))
            .map { ns.substring(with: $0.range) }
    }

    private static func balancedCut(_ words: [String], _ start: Int, _ target: Double,
                                     _ maxChars: Int, _ minLeft: Int) -> Int {
        var bestNat: (Double, Int)? = nil
        var bestPlain: (Double, Int)? = nil
        var endCap = start + 1
        let pairSet = connPairs
        for j in (start + 1)..<words.count {
            let left = spanLen(words, start, j)
            if left > maxChars { break }
            endCap = j
            let key = connKey(words[j])
            let prev = connKey(words[j - 1])
            let nxt = j + 1 < words.count ? connKey(words[j + 1]) : ""
            let d = abs(Double(left) - target)
            let insidePair = pairSet.contains(prev + " " + key)
            let natural = (connWords.contains(key) || pairSet.contains(key + " " + nxt)) && !connWords.contains(prev)
            if natural && !insidePair && left >= minLeft && (bestNat == nil || d < bestNat!.0) {
                bestNat = (d, j)
            }
            let plainOk = !insidePair && !(isNumberWord(words[j - 1]) && isNumberWord(words[j]))
            if plainOk && (bestPlain == nil || d < bestPlain!.0) {
                bestPlain = (d, j)
            }
        }
        if let b = bestNat { return b.1 }
        if let b = bestPlain { return b.1 }
        var end = endCap
        while end > start + 1 && pairSet.contains(connKey(words[end - 1]) + " " + connKey(words[end])) {
            end -= 1
        }
        return end
    }

    private static func splitLongPart(_ part: String, _ maxChars: Int) -> [String] {
        let words = tokenizeKeepEn(part)
        let minLeft = maxChars / 3
        var pieces: [String] = []
        var start = 0
        while start < words.count {
            let rest = spanLen(words, start, words.count)
            if rest <= maxChars {
                pieces.append(words[start...].joined(separator: " "))
                break
            }
            var full = start + 1
            while full < words.count && spanLen(words, start, full + 1) <= maxChars { full += 1 }
            if fits(spanLen(words, start, full), spanLen(words, full, words.count), maxChars) {
                pieces.append(words[start...].joined(separator: " "))
                break
            }
            let nPieces = (rest + maxChars - 1) / maxChars
            let end = balancedCut(words, start, Double(rest) / Double(nPieces), maxChars, minLeft)
            pieces.append(words[start..<end].joined(separator: " "))
            start = end
        }
        return pieces
    }

    /// Port of `pack_sentences_into_chunks`.
    public static func packSentencesIntoChunks(_ sentences: [String], maxChars: Int = 256) -> [String] {
        var finalChunks: [String] = []
        var buffer = ""
        for sentence0 in sentences {
            let sentence = sentence0.trimmingCharacters(in: .whitespacesAndNewlines)
            if sentence.isEmpty { continue }
            if sentence.count > maxChars {
                if !buffer.isEmpty { finalChunks.append(buffer); buffer = "" }
                let ns = sentence as NSString
                let parts = minorPunct.matches(in: sentence, range: NSRange(location: 0, length: ns.length))
                    .map { ns.substring(with: $0.range) }
                // RE_MINOR_PUNCT.split keeps delimiters attached: re-split manually
                let subParts = splitKeepingDelimiters(sentence)
                for part0 in subParts {
                    let part = part0.trimmingCharacters(in: .whitespacesAndNewlines)
                    if part.isEmpty { continue }
                    if fits(buffer.count, part.count, maxChars) {
                        buffer = buffer.isEmpty ? part : buffer + " " + part
                    } else {
                        if !buffer.isEmpty { finalChunks.append(buffer) }
                        buffer = part
                        if buffer.count > maxChars {
                            let pieces = splitLongPart(buffer, maxChars)
                            finalChunks.append(contentsOf: pieces.dropLast())
                            buffer = pieces.last ?? ""
                        }
                    }
                }
                _ = parts
            } else {
                if !buffer.isEmpty && !fits(buffer.count, sentence.count, maxChars) {
                    finalChunks.append(buffer)
                    buffer = sentence
                } else {
                    buffer = buffer.isEmpty ? sentence : buffer + " " + sentence
                }
            }
        }
        if !buffer.isEmpty { finalChunks.append(buffer) }
        return finalChunks.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
    }

    /// re.split with lookbehind keeps the punctuation attached to the following
    /// piece — emulate by scanning for the pattern positions.
    private static func splitKeepingDelimiters(_ s: String) -> [String] {
        let ns = s as NSString
        let matches = minorPunct.matches(in: s, range: NSRange(location: 0, length: ns.length))
        var out: [String] = []
        var last = 0
        for m in matches {
            // lookbehind split: the whitespace match starts AFTER the punct;
            // Python re.split drops the matched whitespace, keeping punct+next.
            out.append(ns.substring(with: NSRange(location: last, length: m.range.location - last)))
            last = m.range.location + m.range.length
        }
        out.append(ns.substring(from: last))
        return out
    }

    // MARK: - Normalization helpers

    private func normalizeKeepCues(_ sentence: String, puncNorm: Bool = false) throws -> String {
        if !sentence.contains("[") && !sentence.contains("<|emotion_") {
            return try g2p.normalize(sentence, puncNorm: puncNorm)
        }
        var parts: [String] = []
        let ns = sentence as NSString
        let matches = Self.emotionSplit.matches(in: sentence, range: NSRange(location: 0, length: ns.length))
        var last = 0
        var idx = 0
        for m in matches {
            if m.range.location > last {
                let frag = ns.substring(with: NSRange(location: last, length: m.range.location - last))
                if !frag.trimmingCharacters(in: .whitespaces).isEmpty {
                    parts.append(try g2p.normalize(frag, puncNorm: false))
                }
            }
            let tag = ns.substring(with: m.range)
            parts.append(Self.emotionTagToken(tag) ?? tag)
            last = m.range.location + m.range.length
            idx += 1
        }
        if last < ns.length {
            let frag = ns.substring(from: last)
            if !frag.trimmingCharacters(in: .whitespaces).isEmpty {
                parts.append(try g2p.normalize(frag, puncNorm: false))
            }
        }
        _ = idx
        return parts.filter { !$0.isEmpty }.joined(separator: " ")
    }

    private static let emotionTagToK: [String: Int] = [
        "chuckle": 1, "cười": 1, "cuoi": 1,
        "sigh": 2, "thở dài": 2, "tho dai": 2,
        "clear throat": 3, "hắng giọng": 3, "hang giong": 3,
    ]

    private static func emotionTagToken(_ tag: String) -> String? {
        var t = tag.trimmingCharacters(in: .whitespaces)
        if t.hasPrefix("<|") { return t }
        if t.hasPrefix("[") && t.hasSuffix("]") { t = String(t.dropFirst().dropLast()).trimmingCharacters(in: .whitespaces).lowercased() }
        guard let k = emotionTagToK[t] else { return nil }
        return "<|emotion_\(k)|>"
    }

    // MARK: - normalize_to_chunks_v3_with_gaps

    public struct Chunks { public let chunks: [String]; public let gaps: [String] }

    /// Port of `normalize_to_chunks_v3_with_gaps` (maxChars=256, minChunkChars=20).
    public func normalizeToChunksV3(text: String, maxChars: Int = 256, minChunkChars: Int = 20) throws -> Chunks {
        if text.isEmpty { return Chunks(chunks: [], gaps: []) }
        let keepCues = text.contains("[") || text.contains("<|emotion_")
        var chunks: [String] = []
        var gaps: [String] = []

        // paragraphs
        let nsAll = text as NSString
        let paraRanges = Self.newlineSplit.matches(in: text, range: NSRange(location: 0, length: nsAll.length))
        var paras: [String] = []
        var last = 0
        for m in paraRanges {
            paras.append(nsAll.substring(with: NSRange(location: last, length: m.range.location - last)))
            last = m.range.location + m.range.length
        }
        paras.append(nsAll.substring(from: last))
        paras = paras.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

        for para in paras {
            let sentences = TextPipeline.splitIntoSentences(para)
            if sentences.isEmpty { continue }
            var normSentences: [String] = []
            for s in sentences {
                normSentences.append(try keepCues ? normalizeKeepCues(s) : g2p.normalize(s, puncNorm: false))
            }
            let paraChunks = TextPipeline.packSentencesIntoChunks(normSentences, maxChars: maxChars)
            if paraChunks.isEmpty { continue }
            if !chunks.isEmpty { gaps.append("para") }
            for (j, ch) in paraChunks.enumerated() {
                if j > 0 { gaps.append("sentence") }
                chunks.append(ch)
            }
        }

        chunks = try chunks.map { try SeaG2P.puncNorm($0) }
        gaps = gaps.enumerated().map { i, g in g == "para" ? g : TextPipeline.classifyGap(chunks[i]) }
        return Self.mergeShortChunks(chunks, gaps, minChars: minChunkChars)
    }

    private static func classifyGap(_ chunk: String) -> String {
        let c = chunk.reversed().first(where: { !$0.isWhitespace })
        return (c == "." || c == "!" || c == "?") ? "sentence" : "minor"
    }

    private static func effectiveLen(_ chunk: String) -> Int {
        let stripped = emotionToken.stringByReplacingMatches(in: chunk, range: NSRange(location: 0, length: (chunk as NSString).length), withTemplate: "")
            .trimmingCharacters(in: .whitespaces)
        return stripped.count
    }

    private static func mergeShortChunks(_ chunks0: [String], _ gaps0: [String], minChars: Int) -> Chunks {
        var chunks = chunks0, gaps = gaps0
        while chunks.count > 1 {
            let short = chunks.indices.filter { effectiveLen(chunks[$0]) < minChars }
            if short.isEmpty { break }
            let i = short.min(by: { effectiveLen(chunks[$0]) < effectiveLen(chunks[$1]) })!
            var sides: [((Bool, Int), String)] = []
            if i < chunks.count - 1 {
                sides.append(((gaps[i] != "para", -chunks[i + 1].count), "R"))
            }
            if i > 0 {
                sides.append(((gaps[i - 1] != "para", -chunks[i - 1].count), "L"))
            }
            let side = sides.max { a, b in
                if a.0.0 != b.0.0 { return !a.0.0 && b.0.0 }  // false < true
                return a.0.1 < b.0.1
            }!.1
            if side == "R" {
                chunks[i] = chunks[i] + " " + chunks.remove(at: i + 1)
                gaps.remove(at: i)
            } else {
                chunks[i - 1] = chunks[i - 1] + " " + chunks.remove(at: i)
                gaps.remove(at: i - 1)
            }
        }
        return Chunks(chunks: chunks, gaps: gaps)
    }

    // MARK: - Phonemize a chunk (phonemize_text_with_emotions)

    private static let attachingPunct = Set(".,!?;:…)]}\"'’”")

    /// Port of `phonemize_text_with_emotions` (no phoneme_dict for now).
    public func phonemizeChunk(_ text: String) throws -> String {
        if !text.contains("[") && !text.contains("<|emotion_") {
            return try g2p.phonemize(text, puncNorm: true)
        }
        var out = ""
        let ns = text as NSString
        let matches = Self.emotionSplit.matches(in: text, range: NSRange(location: 0, length: ns.length))
        var last = 0
        var isOdd = true
        for m in matches {
            if m.range.location > last {
                let frag = ns.substring(with: NSRange(location: last, length: m.range.location - last))
                if !frag.trimmingCharacters(in: .whitespaces).isEmpty {
                    let ph = try g2p.phonemize(frag, puncNorm: false)
                    out = appendPhoneme(out, ph)
                }
            }
            let tag = ns.substring(with: m.range)
            if let tok = Self.emotionTagToken(tag) {
                out = out.isEmpty ? tok : out + " " + tok
            } else {
                let ph = try g2p.phonemize(tag, puncNorm: false)
                out = appendPhoneme(out, ph)
            }
            last = m.range.location + m.range.length
            isOdd.toggle()
        }
        _ = isOdd
        if last < ns.length {
            let frag = ns.substring(from: last)
            if !frag.trimmingCharacters(in: .whitespaces).isEmpty {
                let ph = try g2p.phonemize(frag, puncNorm: false)
                out = appendPhoneme(out, ph)
            }
        }
        return try SeaG2P.puncNorm(out)
    }

    private func appendPhoneme(_ out: String, _ ph: String) -> String {
        if ph.isEmpty { return out }
        if out.isEmpty { return ph }
        if let first = ph.first, Self.attachingPunct.contains(first) { return out + ph }
        return out + " " + ph
    }

    // MARK: - Frame cap / babble guard

    /// Port of `max_expected_frames`.
    public static func maxExpectedFrames(_ phonemes: String) -> Int {
        let stripped = frameMarkup.stringByReplacingMatches(
            in: phonemes, range: NSRange(location: 0, length: (phonemes as NSString).length), withTemplate: "")
        let effLen = stripped.count
        var cap = frameCapSlack + Int(ceil(maxFramesPerPhone * Double(effLen)))
        if isCueOnly(phonemes) {
            return min(cap, singleWordMaxFrames)
        }
        if !phonemes.contains("<|emotion_") {
            let syl = max(1, syllableCount(phonemes))
            if syl <= syllableCapMaxSyl && effLen <= singleWordMaxPhones * syl {
                cap = min(cap, singleWordMaxFrames + syllableCapPerExtra * (syl - 1))
            }
        }
        return cap
    }

    /// Port of `is_cue_only`.
    public static func isCueOnly(_ phonemes: String) -> Bool {
        let ph = phonemes
        guard ph.contains("<|emotion_") else { return false }
        let stripped = frameMarkup.stringByReplacingMatches(
            in: ph, range: NSRange(location: 0, length: (ph as NSString).length), withTemplate: "")
        return !stripped.contains { $0.isLetter }
    }

    /// Port of `syllable_count`.
    public static func syllableCount(_ phonemes: String) -> Int {
        let stripped = frameMarkup.stringByReplacingMatches(
            in: phonemes, range: NSRange(location: 0, length: (phonemes as NSString).length), withTemplate: "")
        var total = 0
        for tok0 in stripped.split(separator: " ") {
            let tok = String(tok0)
            var groups = 0, inV = false, consonantSeen = true
            for ch in tok {
                if ipaVowels.contains(ch) {
                    if !inV && consonantSeen { groups += 1 }
                    inV = true; consonantSeen = false
                } else if ch == "ː" || ch == "ˈ" || ch == "ˌ" || ch.isNumber {
                    if ch == "ˈ" || ch == "ˌ" {
                        if groups > 0 { inV = false; consonantSeen = true }
                    } else {
                        inV = false
                    }
                } else {
                    inV = false; consonantSeen = true
                }
            }
            if tok.contains(where: { $0.isLetter }) {
                total += max(1, groups)
            }
        }
        return total
    }

    /// Port of `count_speech_bursts`.
    public static func countSpeechBursts(_ wav: [Float], sampleRate: Int) -> Int {
        let hop = max(1, sampleRate / 100)
        let n = wav.count / hop
        if n == 0 { return 0 }
        var env = [Float](repeating: 0, count: n)
        for i in 0..<n {
            var sum: Float = 0
            for j in 0..<hop {
                let x = wav[i * hop + j]
                sum += x * x
            }
            env[i] = sqrt(sum / Float(hop))
        }
        guard let peak = env.max(), peak > 1e-6 else { return 0 }
        let thresh = peak * pow(10, burstThreshDB / 20)
        let on = env.map { $0 > thresh }
        let minGap = max(1, burstMinGapMs / 10)
        let minLen = max(1, burstMinMs / 10)
        var bursts: [(Int, Int)] = []
        var start: Int? = nil, lastOn = 0
        for (i, o) in on.enumerated() {
            if o {
                if start == nil { start = i }
                else if i - lastOn > minGap { bursts.append((start!, lastOn)); start = i }
                lastOn = i
            }
        }
        if let s = start { bursts.append((s, lastOn)) }
        return bursts.filter { $0.1 - $0.0 + 1 >= minLen }.count
    }

    public struct BabbleResult { public let suspect: Bool; public let syllables: Int; public let bursts: Int; public let nFrames: Int }

    /// Port of `babble_suspect`.
    public static func babbleSuspect(_ wav: [Float], sampleRate: Int, phonemes: String,
                                     capFrames: Int, nFrames: Int? = nil) -> BabbleResult {
        let nf = nFrames ?? Int((Double(wav.count) / (Double(sampleRate) / framesPerSec)).rounded())
        if isCueOnly(phonemes) {
            return BabbleResult(suspect: nf >= capFrames - 1, syllables: 0, bursts: 0, nFrames: nf)
        }
        let syl = syllableCount(phonemes)
        if syl == 0 || syl > babbleMaxSyllables || phonemes.contains("<|emotion_") {
            return BabbleResult(suspect: false, syllables: syl, bursts: 0, nFrames: 0)
        }
        let bursts = countSpeechBursts(wav, sampleRate: sampleRate)
        let hitCap = syl <= 2 && nf >= capFrames - 1
        return BabbleResult(suspect: bursts > syl || hitCap, syllables: syl, bursts: bursts, nFrames: nf)
    }

    public static func babblePrefer(_ new: BabbleResult, _ old: BabbleResult) -> Bool {
        if new.suspect != old.suspect { return !new.suspect }
        if new.bursts != old.bursts { return new.bursts < old.bursts }
        return new.nFrames < old.nFrames
    }

    // MARK: - Joining audio chunks

    /// Port of `pause_pad_samples` + `join_audio_chunks(silence_ps:)`.
    /// `gaps[i]` = silence seconds between chunk i and i+1.
    public static func joinAudioChunks(_ chunks: [[Float]], sampleRate: Int, silencePs: [Double]) -> [Float] {
        guard !chunks.isEmpty else { return [] }
        var parts: [[Float]] = [chunks[0]]
        for i in 1..<chunks.count {
            let pause = i - 1 < silencePs.count ? silencePs[i - 1] : 0.0
            let pad = pausePadSamples(prev: chunks[i - 1], next: chunks[i], sampleRate: sampleRate, pauseS: pause)
            if pad > 0 { parts.append([Float](repeating: 0, count: pad)) }
            parts.append(chunks[i])
        }
        return parts.flatMap { $0 }
    }

    /// Port of `pause_pad_samples` + `edge_silence`.
    public static func pausePadSamples(prev: [Float], next: [Float], sampleRate: Int, pauseS: Double) -> Int {
        let (_, prevTail) = edgeSilence(prev, sampleRate: sampleRate)
        var tail = prevTail
        let (prevLead, _) = edgeSilence(prev, sampleRate: sampleRate)
        if prevLead == prev.count { tail = prev.count }
        let (nextLead, _) = edgeSilence(next, sampleRate: sampleRate)
        return max(0, Int(pauseS * Double(sampleRate)) - tail - nextLead)
    }

    /// Port of `edge_silence`: (lead, tail) silent samples, thresh -45dB, 10ms windows.
    static func edgeSilence(_ wav: [Float], sampleRate: Int, threshDB: Float = -45.0, winS: Double = 0.01) -> (Int, Int) {
        let n = wav.count
        let win = max(1, Int(winS * Double(sampleRate)))
        let nWin = n / win
        if nWin == 0 { return (n, 0) }
        var env = [Float](repeating: 0, count: nWin)
        for i in 0..<nWin {
            var sum: Float = 0
            for j in 0..<win { let x = wav[i * win + j]; sum += abs(x) }
            env[i] = sum / Float(win)
        }
        let thresh = pow(10, threshDB / 20)
        var above: [Int] = []
        for (i, e) in env.enumerated() where e > thresh { above.append(i) }
        if above.isEmpty { return (n, 0) }
        return (above[0] * win, n - (above.last! + 1) * win)
    }

    /// Port of `gaps_to_silence`.
    public static func gapsToSilence(_ gaps: [String]) -> [Double] {
        gaps.map { gapSilence[$0] ?? gapSilence["sentence"]! }
    }
}
