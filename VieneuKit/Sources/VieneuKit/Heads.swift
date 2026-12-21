import Foundation

/// Loaded `heads.bin` + `heads.json` (converted from vieneu_v3_heads.npz):
/// tied text/audio embeddings and the speaker-anchor projection.
public struct VieHeads {
    public let textEmb: [Float]      // (Vt, H) row-major
    public let audioEmb: [Float]     // (nVq, Va, H) row-major
    public let textVocab: Int
    public let audioVocab: Int
    public let hidden: Int
    public let nVq: Int

    // speaker anchor projection (optional in config; present for v3 update models)
    public let xvecW: [Float]?       // (H, spkDim)
    public let xvecB: [Float]?
    public let xvecLnW: [Float]?
    public let xvecLnB: [Float]?
    public let xvecLnEps: Float

    public init(dir: URL, nVq: Int, hidden: Int) throws {
        let binURL = dir.appendingPathComponent("heads.bin")
        let jsonURL = dir.appendingPathComponent("heads.json")
        let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: jsonURL)) as! [String: [String: Any]]
        let data = try Data(contentsOf: binURL)
        let floats = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }

        func slice(_ key: String) -> (shape: [Int], offset: Int) {
            let e = manifest[key]!
            return (e["shape"] as! [Int], e["offset"] as! Int / MemoryLayout<Float>.size)
        }

        let (ts, to) = slice("text_emb")
        textVocab = ts[0]; self.hidden = ts[1]
        textEmb = Array(floats[to..<(to + ts[0] * ts[1])])

        let (as_, ao) = slice("audio_emb")
        self.nVq = as_[0]; audioVocab = as_[1]
        audioEmb = Array(floats[ao..<(ao + as_[0] * as_[1] * as_[2])])

        if let (ws, wo) = Optional(slice("xvec_w")), let (bs, bo) = Optional(slice("xvec_b")),
           let (lws, lwo) = Optional(slice("xvec_ln_w")), let (lbs, lbo) = Optional(slice("xvec_ln_b")),
           let epsE = manifest["xvec_ln_eps"],
           let epsArr = epsE["offset"] as? Int {
            // xvec_ln_eps is a 0-d array; offset points at its single float.
            xvecW = Array(floats[wo..<(wo + ws[0] * ws[1])])
            xvecB = Array(floats[bo..<(bo + bs[0])])
            xvecLnW = Array(floats[lwo..<(lwo + lws[0])])
            xvecLnB = Array(floats[lbo..<(lbo + lbs[0])])
            xvecLnEps = floats[epsArr / MemoryLayout<Float>.size]
        } else {
            xvecW = nil; xvecB = nil; xvecLnW = nil; xvecLnB = nil; xvecLnEps = 0
        }
    }

    /// rows: (T, nVq+1) token ids → (T, H) embeddings, flattened row-major.
    /// Mirrors `_embed_rows`: text_emb[row0] + Σ_ch audio_emb[ch][id] (skip pad)
    /// + optional speaker anchor broadcast.
    public func embedRows(_ rows: [[Int32]], audioPad: Int32, anchor: [Float]?) -> [Float] {
        let T = rows.count, H = hidden
        var out = [Float](repeating: 0, count: T * H)
        for t in 0..<T {
            let row = rows[t]
            let tid = Int(row[0])
            for h in 0..<H { out[t * H + h] = textEmb[tid * H + h] }
            for ch in 0..<nVq {
                let id = row[ch + 1]
                if id != audioPad {
                    let base = (ch * audioVocab + Int(id)) * H
                    for h in 0..<H { out[t * H + h] += audioEmb[base + h] }
                }
            }
            if let a = anchor {
                for h in 0..<H { out[t * H + h] += a[h] }
            }
        }
        return out
    }

    /// 192-d speaker embedding → (H,) anchor. Mirrors `_speaker_anchor`.
    public func speakerAnchor(_ emb: [Float]) throws -> [Float] {
        guard let w = xvecW, let b = xvecB, let lnw = xvecLnW, let lnb = xvecLnB else {
            throw VieHeadsError.noXvec
        }
        let H = hidden, D = emb.count
        var v = [Float](repeating: 0, count: H)
        for h in 0..<H {
            var acc = b[h]
            let wbase = h * D
            for d in 0..<D { acc += emb[d] * w[wbase + d] }
            v[h] = acc
        }
        // LayerNorm (biased variance) over H
        let mean = v.reduce(0, +) / Float(H)
        var varSum: Float = 0
        for x in v { let d = x - mean; varSum += d * d }
        let inv = 1.0 / sqrt(varSum / Float(H) + xvecLnEps)
        for h in 0..<H { v[h] = (v[h] - mean) * inv * lnw[h] + lnb[h] }
        return v
    }

    /// logits = vec(H) @ table(V,H).T → (V,)
    public func logits(_ vec: [Float], table: [Float], vocab: Int) -> [Float] {
        var out = [Float](repeating: 0, count: vocab)
        for v in 0..<vocab {
            let base = v * hidden
            var acc: Float = 0
            for h in 0..<hidden { acc += vec[h] * table[base + h] }
            out[v] = acc
        }
        return out
    }

    /// audio_emb slice for channel ch → (Va, H) view offset helper
    public func audioChannelOffset(_ ch: Int) -> Int { ch * audioVocab * hidden }
}

public enum VieHeadsError: Error { case noXvec }
