import Foundation
import SeaG2PC

/// Swift wrapper over the sea-g2p C ABI (same Rust core as the Python package).
/// One handle per instance; not thread-safe — serialize calls externally.
public final class SeaG2P {
    private var handle: OpaquePointer?

    public init(dictPath: String) throws {
        guard let h = dictPath.withCString({ sea_g2p_open($0) }) else {
            throw SeaG2PError.openFailed(Self.lastError())
        }
        handle = h
    }

    deinit { if let h = handle { sea_g2p_close(h) } }

    private static func lastError() -> String {
        sea_g2p_last_error().map { String(cString: $0) } ?? "unknown"
    }

    private func call(_ body: (OpaquePointer) -> UnsafeMutablePointer<CChar>?) throws -> String {
        guard let h = handle else { throw SeaG2PError.closed }
        guard let out = body(h) else { throw SeaG2PError.callFailed(Self.lastError()) }
        defer { sea_g2p_string_free(out) }
        return String(cString: out)
    }

    /// Full pipeline: normalize (punc_norm applied) then phonemize — mirrors
    /// `SEAPipeline.run(text, punc_norm:)`.
    public func phonemize(_ text: String, puncNorm: Bool = true) throws -> String {
        try call { sea_g2p_phonemize($0, text, puncNorm ? 1 : 0) }
    }

    /// Normalization only — the length a chunker should measure.
    public func normalize(_ text: String, puncNorm: Bool = false) throws -> String {
        try call { sea_g2p_normalize($0, text, puncNorm ? 1 : 0) }
    }

    /// The trailing-punctuation rule as a pure string op (no handle needed).
    public static func puncNorm(_ text: String) throws -> String {
        guard let out = text.withCString({ sea_g2p_punc_norm($0) }) else {
            throw SeaG2PError.callFailed(lastError())
        }
        defer { sea_g2p_string_free(out) }
        return String(cString: out)
    }
}

public enum SeaG2PError: Error, CustomStringConvertible {
    case openFailed(String)
    case callFailed(String)
    case closed
    public var description: String {
        switch self {
        case .openFailed(let m): return "sea_g2p_open failed: \(m)"
        case .callFailed(let m): return "sea_g2p call failed: \(m)"
        case .closed: return "SeaG2P handle closed"
        }
    }
}
