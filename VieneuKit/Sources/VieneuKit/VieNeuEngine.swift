import Foundation

/// Port of `OnnxV3LiteEngine` (onnx_runtime_lite.py) — torch-free v3 Turbo
/// inference: prefill → per-frame acoustic + decode_step → MOSS codec decode.
/// Single-threaded use; callers serialize.
public final class VieNeuEngine {
    public static let sampleRate = 48_000

    public struct Config {
        public var nVq = 16
        public var hidden = 768
        public var numLayers = 12
        public var localLayers = 1
        public var localHeads = 8
        public var audioPad: Int32 = 1024
        public var tps: Int32 = 0     // text_prompt_start
        public var tpe: Int32 = 0     // text_prompt_end
        public var sgs: Int32 = 0     // speech_generation_start
        public var eosSpeech: Int32 = 0
        public var refSlot: Int32 = 7
        public var textVocab = 419
        public var defaultStyleId: Int32 = 16
        public var useSpeakerEmbedding = false
        public var speakerEmbeddingDim = 192
    }

    public struct Sampling {
        public var temperature: Float = 0.8
        public var topK: Int = 25
        public var topP: Float = 0.95
        public var maxNewFrames: Int = 300
        public var repetitionPenalty: Float = 1.2
        public var repetitionWindow: Int = 64
        public init() {}
    }

    public let cfg: Config
    public let heads: VieHeads
    public let tokenizer: VieBPE

    private let env: ORT.Env
    private let sessPre: ORT.Session
    private let sessDec: ORT.Session
    private let sessAc: ORT.Session
    private let sessCodecStep: ORT.Session?
    private let codecFullOutNames: [String]

    private let L: Int
    private let Lloc: Int
    private let nHloc: Int
    private let hdLoc: Int

    // codec streaming state spec (from codec_browser_onnx_meta.json)
    private struct StateSpec {
        struct TransformerOffset { let input: String; let output: String; let shape: [Int64]; let isInt32: Bool }
        struct AttnCache {
            let offsetIn: String; let offsetOut: String
            let keysIn: String; let keysOut: String
            let valsIn: String; let valsOut: String
            let posIn: String; let posOut: String
            let offsetShape: [Int64]; let cacheShape: [Int64]; let posShape: [Int64]
        }
        var transformers: [TransformerOffset] = []
        var caches: [AttnCache] = []
    }
    private let codecSpec: StateSpec?

    public init(modelDir: URL, codecDir: URL, threads: Int32 = 0) throws {
        // config.json
        let cfgData = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
        let c = try JSONSerialization.jsonObject(with: cfgData) as! [String: Any]
        var cfg = Config()
        cfg.nVq = c["n_vq"] as? Int ?? 16
        cfg.hidden = c["hidden_size"] as? Int ?? 768
        cfg.numLayers = c["num_hidden_layers"] as? Int ?? 12
        cfg.localLayers = c["local_num_hidden_layers"] as? Int ?? 1
        cfg.localHeads = c["local_num_attention_heads"] as? Int ?? 8
        cfg.audioPad = Int32(c["audio_pad_token_id"] as? Int ?? 1024)
        cfg.tps = Int32(c["text_prompt_start_token_id"] as? Int ?? 0)
        cfg.tpe = Int32(c["text_prompt_end_token_id"] as? Int ?? 0)
        cfg.sgs = Int32(c["speech_generation_start_token_id"] as? Int ?? 0)
        cfg.eosSpeech = Int32(c["speech_generation_end_token_id"] as? Int ?? 0)
        cfg.refSlot = Int32(c["audio_ref_slot_token_id"] as? Int ?? 7)
        cfg.textVocab = c["text_vocab_size"] as? Int ?? 419
        cfg.defaultStyleId = Int32(c["default_style_token_id"] as? Int ?? 16)
        cfg.useSpeakerEmbedding = c["use_speaker_embedding"] as? Bool ?? false
        cfg.speakerEmbeddingDim = c["speaker_embedding_dim"] as? Int ?? 192
        self.cfg = cfg
        L = cfg.numLayers
        Lloc = cfg.localLayers
        nHloc = cfg.localHeads
        hdLoc = cfg.hidden / cfg.localHeads

        heads = try VieHeads(dir: modelDir, nVq: cfg.nVq, hidden: cfg.hidden)
        tokenizer = try VieBPE(tokenizerJSONPath: modelDir.appendingPathComponent("tokenizer.json").path)

        env = try ORT.Env()
        sessPre = try ORT.Session(env: env, modelPath: modelDir.appendingPathComponent("vieneu_prefill.onnx").path, intraOpThreads: threads)
        sessDec = try ORT.Session(env: env, modelPath: modelDir.appendingPathComponent("vieneu_decode_step.onnx").path, intraOpThreads: threads)
        sessAc = try ORT.Session(env: env, modelPath: modelDir.appendingPathComponent("vieneu_acoustic_cached.onnx").path, intraOpThreads: threads)

        // Codec streaming decode session + spec
        var spec: StateSpec? = nil
        var stepSession: ORT.Session? = nil
        let metaURL = codecDir.appendingPathComponent("codec_browser_onnx_meta.json")
        if let metaData = try? Data(contentsOf: metaURL),
           let meta = try? JSONSerialization.jsonObject(with: metaData) as? [String: Any],
           let sd = meta["streaming_decode"] as? [String: Any] {
            var s = StateSpec()
            for t in sd["transformer_offsets"] as? [[String: Any]] ?? [] {
                s.transformers.append(.init(
                    input: t["input_name"] as! String, output: t["output_name"] as! String,
                    shape: (t["shape"] as! [Int]).map(Int64.init),
                    isInt32: (t["dtype"] as? String) == "int32"))
            }
            for a in sd["attention_caches"] as? [[String: Any]] ?? [] {
                s.caches.append(.init(
                    offsetIn: a["offset_input_name"] as! String, offsetOut: a["offset_output_name"] as! String,
                    keysIn: a["cached_keys_input_name"] as! String, keysOut: a["cached_keys_output_name"] as! String,
                    valsIn: a["cached_values_input_name"] as! String, valsOut: a["cached_values_output_name"] as! String,
                    posIn: a["cached_positions_input_name"] as! String, posOut: a["cached_positions_output_name"] as! String,
                    offsetShape: (a["offset_shape"] as! [Int]).map(Int64.init),
                    cacheShape: (a["cache_shape"] as! [Int]).map(Int64.init),
                    posShape: (a["positions_shape"] as! [Int]).map(Int64.init)))
            }
            spec = s
            stepSession = try ORT.Session(env: env,
                modelPath: codecDir.appendingPathComponent("moss_audio_tokenizer_decode_step.onnx").path,
                intraOpThreads: threads)
        }
        codecSpec = spec
        sessCodecStep = stepSession
        codecFullOutNames = []
    }

    // MARK: - Prompt build

    private func buildRows(phonemes: String, refCodes: [[Int32]]?, styleId: Int32) -> [[Int32]] {
        let phoneIds = tokenizer.encode(phonemes).map { Int32($0) }
        var textIds = [styleId, cfg.tps] + phoneIds + [cfg.tpe]
        var rows = textIds.map { row -> [Int32] in
            var r = [Int32](repeating: cfg.audioPad, count: cfg.nVq + 1)
            r[0] = row
            return r
        }
        if let rc = refCodes {
            for r in rc {
                var row = [Int32](repeating: cfg.audioPad, count: cfg.nVq + 1)
                row[0] = cfg.refSlot
                for ch in 0..<cfg.nVq { row[ch + 1] = r[ch] }
                rows.append(row)
            }
        }
        return rows
    }

    private func speakerAnchor(_ emb: [Float]?) throws -> [Float]? {
        guard cfg.useSpeakerEmbedding else { return nil }
        guard let e = emb else { throw VieNeuEngineError.noSpeakerEmb }
        return try heads.speakerAnchor(e)
    }

    // MARK: - Sampling (port of _sample)

    private func sampleChannel(_ logits0: [Float], sampling s: Sampling,
                               history: RepetitionHistory?, channel: Int) -> Int {
        var logits = logits0
        let V = logits.count
        if s.repetitionPenalty != 1.0, let hist = history, channel >= 0 {
            for code in hist.codes(channel: channel) {
                let sel = logits[Int(code)]
                logits[Int(code)] = sel < 0 ? sel * s.repetitionPenalty : sel / s.repetitionPenalty
            }
        }
        if s.temperature <= 0 {
            return logits.indices.max(by: { logits[$0] < logits[$1] }) ?? 0
        }
        for i in 0..<V { logits[i] /= s.temperature }
        // top_k first
        var cand = Array(0..<V)
        if s.topK > 0 && s.topK < V {
            cand = Array(logits.indices.sorted(by: { logits[$0] > logits[$1] }).prefix(s.topK))
        }
        var cs = cand.map { logits[$0] }
        let order = cs.indices.sorted { cs[$0] > cs[$1] }
        cand = order.map { cand[$0] }
        cs = order.map { cs[$0] }
        // softmax
        let mx = cs.max() ?? 0
        var exps = cs.map { exp($0 - mx) }
        let sum = exps.reduce(0, +)
        for i in 0..<exps.count { exps[i] /= sum }
        var probs = exps
        if s.topP < 1.0 {
            var keep = [Bool](repeating: false, count: probs.count)
            var cum: Float = 0
            for i in 0..<probs.count {
                let p = probs[i]
                if cum + p - p < s.topP { keep[i] = true }  // (cumsum - p) < top_p
                cum += p
            }
            var keptSum: Float = 0
            for i in 0..<probs.count where keep[i] { keptSum += probs[i] }
            if keptSum > 0 { for i in 0..<probs.count { probs[i] = keep[i] ? probs[i] / keptSum : 0 } }
        }
        // np.random.choice equivalent
        let r = Float.random(in: 0..<1) * probs.reduce(0, +)
        var acc: Float = 0
        for i in 0..<probs.count {
            acc += probs[i]
            if r <= acc { return cand[i] }
        }
        return cand.last ?? 0
    }

    // MARK: - Acoustic frame (port of _acoustic_frame)

    private struct AcOut {
        var codes: [Int32]
        var eos: Bool
        var hiddenLast: [Float]          // (H,) last-position hidden for backbone step? no — acoustic hidden only
        var presentK: [ORT.Value]
        var presentV: [ORT.Value]
    }

    private func emptyPastAcoustic() -> [String: ORT.Input] {
        var feed: [String: ORT.Input] = [:]
        for i in 0..<Lloc {
            feed["past_k_\(i)"] = .tensor(.float([]), shape: [1, Int64(nHloc), 0, Int64(hdLoc)])
            feed["past_v_\(i)"] = .tensor(.float([]), shape: [1, Int64(nHloc), 0, Int64(hdLoc)])
        }
        return feed
    }

    private func acousticFrame(h: [Float], sampling s: Sampling,
                               history: RepetitionHistory?) throws -> (codes: [Int32], eos: Bool, pk: [ORT.Value], pv: [ORT.Value]) {
        let H = cfg.hidden
        // cond = h, txt = text_emb[sgs]
        var tok = [Float](repeating: 0, count: 2 * H)
        tok.replaceSubrange(0..<H, with: h)
        let sgsBase = Int(cfg.sgs) * H
        for i in 0..<H { tok[H + i] = heads.textEmb[sgsBase + i] }

        var feed: [String: ORT.Input] = [
            "token_emb": .tensor(.float(tok), shape: [1, 2, Int64(H)]),
            "position_ids": .tensor(.int64([0, 1]), shape: [1, 2]),
        ]
        feed.merge(emptyPastAcoustic()) { _, new in new }
        var out = try sessAc.run(feed)
        var hidden = try out["hidden"]!.floats()
        var pk = try collectPresent(out, prefix: "present_k_", count: Lloc)
        var pv = try collectPresent(out, prefix: "present_v_", count: Lloc)
        // slot0 = hidden[0,0]; channel0 sampled from hidden[0,1]
        let slot0 = Array(hidden[0..<H])
        let vec1 = Array(hidden[H..<(2 * H)])
        var codes: [Int32] = []
        let logits0 = heads.logits(vec1, table: Array(heads.audioEmb[heads.audioChannelOffset(0)..<(heads.audioChannelOffset(0) + heads.audioVocab * H)]), vocab: heads.audioVocab)
        let c0 = Int32(sampleChannel(logits0, sampling: s, history: history, channel: 0))
        history?.add(channel: 0, code: c0)
        codes.append(c0)

        for ch in 1..<cfg.nVq {
            // emb = audio_emb[ch-1][codes.last]
            let prevCode = Int(codes.last!)
            let embBase = (heads.audioChannelOffset(ch - 1) + prevCode * H)
            let emb = Array(heads.audioEmb[embBase..<(embBase + H)])
            var f: [String: ORT.Input] = [
                "token_emb": .tensor(.float(emb), shape: [1, 1, Int64(H)]),
                "position_ids": .tensor(.int64([Int64(ch + 1)]), shape: [1, 1]),
            ]
            for i in 0..<Lloc {
                f["past_k_\(i)"] = .value(pk[i])
                f["past_v_\(i)"] = .value(pv[i])
            }
            out = try sessAc.run(f)
            hidden = try out["hidden"]!.floats()
            pk = try collectPresent(out, prefix: "present_k_", count: Lloc)
            pv = try collectPresent(out, prefix: "present_v_", count: Lloc)
            let vec = Array(hidden[0..<H])
            let logits = heads.logits(vec, table: Array(heads.audioEmb[heads.audioChannelOffset(Int(ch))..<(heads.audioChannelOffset(Int(ch)) + heads.audioVocab * H)]), vocab: heads.audioVocab)
            let code = Int32(sampleChannel(logits, sampling: s, history: history, channel: Int(ch)))
            history?.add(channel: Int(ch), code: code)
            codes.append(code)
        }
        // eos check: slot0 @ text_emb.T argmax == eos_speech
        let tl = heads.logits(slot0, table: heads.textEmb, vocab: heads.textVocab)
        let eosIdx = tl.indices.max(by: { tl[$0] < tl[$1] }) ?? 0
        return (codes, Int32(eosIdx) == cfg.eosSpeech, pk, pv)
    }

    private func collectPresent(_ out: [String: ORT.Value], prefix: String, count: Int) throws -> [ORT.Value] {
        var res: [ORT.Value] = []
        for i in 0..<count {
            guard let v = out["\(prefix)\(i)"] else { throw VieNeuEngineError.missingOutput("\(prefix)\(i)") }
            res.append(v)
        }
        return res
    }

    // MARK: - Codec decode (streaming decode_step, 25-frame windows)

    private struct CodecState {
        var tensors: [String: ORT.Value] = [:]
    }

    private func newCodecState() throws -> CodecState {
        guard let spec = codecSpec else { throw VieNeuEngineError.noCodec }
        var st = CodecState()
        // Python: transformer_offsets zeros, attention offsets zeros,
        // cached_positions = -1 (marks empty slots).
        for t in spec.transformers {
            st.tensors[t.input] = try sessPre.makeOwnedValue(
                t.isInt32 ? .int32([Int32](repeating: 0, count: Int(t.shape.reduce(1, *)))) : .float([Float](repeating: 0, count: Int(t.shape.reduce(1, *)))),
                shape: t.shape)
        }
        for a in spec.caches {
            st.tensors[a.offsetIn] = try sessPre.makeOwnedValue(
                .int32([Int32](repeating: 0, count: Int(a.offsetShape.reduce(1, *)))), shape: a.offsetShape)
            st.tensors[a.keysIn] = try sessPre.makeOwnedValue(
                .float([Float](repeating: 0, count: Int(a.cacheShape.reduce(1, *)))), shape: a.cacheShape)
            st.tensors[a.valsIn] = try sessPre.makeOwnedValue(
                .float([Float](repeating: 0, count: Int(a.cacheShape.reduce(1, *)))), shape: a.cacheShape)
            st.tensors[a.posIn] = try sessPre.makeOwnedValue(
                .int32([Int32](repeating: -1, count: Int(a.posShape.reduce(1, *)))), shape: a.posShape)
        }
        return st
    }

    /// Decode `frames` (K x nVq int32) through the streaming codec.
    /// Returns mono Float32 PCM @48kHz.
    public func decodeCodes(_ frames: [[Int32]]) throws -> [Float] {
        guard let sess = sessCodecStep, let spec = codecSpec else {
            throw VieNeuEngineError.noCodec
        }
        var state = try newCodecState()
        var pcm: [Float] = []
        let window = 25
        var i = 0
        while i < frames.count {
            let k = min(window, frames.count - i)
            let chunk = Array(frames[i..<(i + k)])
            // flatten to (1, K, nVq) int32
            var flat = [Int32](repeating: 0, count: k * Int(cfg.nVq))
            for r in 0..<k { for c in 0..<Int(cfg.nVq) { flat[r * Int(cfg.nVq) + c] = chunk[r][c] } }
            var feed: [String: ORT.Input] = [
                "audio_codes": .tensor(.int32(flat), shape: [1, Int64(k), Int64(cfg.nVq)]),
                "audio_code_lengths": .tensor(.int32([Int32(k)]), shape: [1]),
            ]
            for (name, value) in state.tensors { feed[name] = .value(value) }
            let out = try sess.run(feed)
            // audio: (1, 2, T) float; audio_lengths: (1,) int32
            let audio = try out["audio"]!.floats()
            let audioShape = out["audio"]!.shape
            let lengths = try out["audio_lengths"]!.int32s()
            let T = Int(audioShape.last ?? 0)
            let C = Int(audioShape.count > 1 ? audioShape[1] : 1)
            let usable = min(Int(lengths.first ?? Int32(T)), T)
            // mean over channel axis
            for t in 0..<usable {
                var acc: Float = 0
                for c in 0..<C { acc += audio[c * T + t] }
                pcm.append(acc / Float(C))
            }
            // thread state
            for t in spec.transformers { state.tensors[t.input] = out[t.output] }
            for a in spec.caches {
                state.tensors[a.offsetIn] = out[a.offsetOut]
                state.tensors[a.keysIn] = out[a.keysOut]
                state.tensors[a.valsIn] = out[a.valsOut]
                state.tensors[a.posIn] = out[a.posOut]
            }
            i += k
        }
        return pcm
    }

    // MARK: - Synthesis (port of infer, non-streaming)

    /// Synthesize one phoneme string → 48kHz mono PCM.
    public func infer(phonemes: String, refCodes: [[Int32]]?, speakerEmb: [Float]?,
                      sampling: Sampling = Sampling(), frameCap: Bool = true) throws -> [Float] {
        var maxFrames = sampling.maxNewFrames
        if frameCap {
            maxFrames = min(maxFrames, TextPipeline.maxExpectedFrames(phonemes))
        }
        let anchor = try speakerAnchor(speakerEmb)
        let rows = buildRows(phonemes: phonemes, refCodes: refCodes, styleId: cfg.defaultStyleId)
        let promptEmbeds = heads.embedRows(rows, audioPad: cfg.audioPad, anchor: anchor)
        let Tprompt = rows.count

        func genOnce() throws -> [[Int32]] {
            // prefill
            var feed: [String: ORT.Input] = [
                "inputs_embeds": .tensor(.float(promptEmbeds), shape: [1, Int64(Tprompt), Int64(cfg.hidden)]),
            ]
            let pre = try sessPre.run(feed)
            var pastK = try collectPresent(pre, prefix: "present_k_", count: L)
            var pastV = try collectPresent(pre, prefix: "present_v_", count: L)
            let hiddenOut = try pre["hidden"]!.floats()
            var h = Array(hiddenOut[(Tprompt - 1) * cfg.hidden..<(Tprompt * cfg.hidden)])
            let hist = RepetitionHistory(channels: Int(cfg.nVq), window: sampling.repetitionWindow)
            var frames: [[Int32]] = []

            for t in 0..<maxFrames {
                let (codes, eos, pk, pv) = try acousticFrame(h: h, sampling: sampling, history: hist)
                frames.append(codes)
                if eos { break }
                // backbone decode_step
                var slot = [Int32](repeating: cfg.audioPad, count: Int(cfg.nVq) + 1)
                slot[0] = cfg.sgs
                for ch in 0..<Int(cfg.nVq) { slot[ch + 1] = codes[ch] }
                let se = heads.embedRows([slot], audioPad: cfg.audioPad, anchor: anchor)
                var f: [String: ORT.Input] = [
                    "inputs_embeds": .tensor(.float(se), shape: [1, 1, Int64(cfg.hidden)]),
                    "position_ids": .tensor(.int64([Int64(Tprompt + t)]), shape: [1, 1]),
                ]
                for i in 0..<L {
                    f["past_k_\(i)"] = .value(pastK[i])
                    f["past_v_\(i)"] = .value(pastV[i])
                }
                let out = try sessDec.run(f)
                let hOut = try out["hidden"]!.floats()
                h = Array(hOut[0..<cfg.hidden])
                pastK = try collectPresent(out, prefix: "present_k_", count: L)
                pastV = try collectPresent(out, prefix: "present_v_", count: L)
            }
            return frames
        }

        var frames = try genOnce()
        guard !frames.isEmpty else { return [] }
        var wav = try decodeCodes(frames)
        // babble guard
        if sampling.repetitionPenalty != 0 {
            var best = TextPipeline.babbleSuspect(wav, sampleRate: Self.sampleRate,
                                                 phonemes: phonemes, capFrames: maxFrames, nFrames: frames.count)
            var tries = 0
            while best.suspect && tries < TextPipeline.babbleMaxRetries {
                let f2 = try genOnce()
                tries += 1
                if f2.isEmpty { continue }
                let w2 = try decodeCodes(f2)
                let cand = TextPipeline.babbleSuspect(w2, sampleRate: Self.sampleRate,
                                                      phonemes: phonemes, capFrames: maxFrames, nFrames: f2.count)
                if TextPipeline.babblePrefer(cand, best) {
                    frames = f2; wav = w2; best = cand
                }
            }
        }
        return wav
    }
}

/// Per-codebook sliding-window repetition history (port of rep_history.py).
final class RepetitionHistory {
    private var counts: [[Int: Int]]
    private var order: [[Int]]
    private let window: Int
    private var channelCodes: Set<Int> = []

    init(channels: Int, window: Int) {
        counts = [[Int: Int]](repeating: [:], count: channels)
        order = [[Int]](repeating: [], count: channels)
        self.window = window
    }

    func add(channel: Int, code: Int32) {
        let c = Int(code)
        counts[channel][c, default: 0] += 1
        if window > 0 {
            order[channel].append(c)
            if order[channel].count > window {
                let old = order[channel].removeFirst()
                if let n = counts[channel][old] {
                    if n <= 1 { counts[channel].removeValue(forKey: old) }
                    else { counts[channel][old] = n - 1 }
                }
            }
        }
        channelCodes.insert(channel)
    }

    func codes(channel: Int) -> [Int] { Array(counts[channel].keys) }
    func isEmpty(channel: Int) -> Bool { counts[channel].isEmpty }
}

public enum VieNeuEngineError: Error {
    case noSpeakerEmb
    case noCodec
    case missingOutput(String)
}
