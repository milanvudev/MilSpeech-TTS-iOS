import Foundation
import SoxrC

/// Mono float32 resampling via libsoxr HQ — same library + quality the Python
/// pipeline uses (`soxr.resample(..., quality='HQ')`), so reference-audio
/// features match the original numerics.
public enum AudioResample {

    /// Resample mono float samples `x` @ `srIn` → @ `srOut`.
    public static func resample(_ x: [Float], from srIn: Double, to srOut: Double) throws -> [Float] {
        guard !x.isEmpty else { return x }
        if srIn == srOut { return x }
        let cap = Int(Double(x.count) * srOut / srIn) + 8192
        var out = [Float](repeating: 0, count: cap)
        let n = x.withUnsafeBufferPointer { ib in
            out.withUnsafeMutableBufferPointer { ob in
                soxr_resample_f32(ib.baseAddress, Int32(x.count), srIn, srOut,
                                  ob.baseAddress, Int32(cap))
            }
        }
        guard n >= 0 else { throw ResampleError.failed }
        return Array(out.prefix(Int(n)))
    }
}

public enum ResampleError: Error {
    case failed
}
