import Foundation
import ONNXRuntimeC

/// Minimal ONNX Runtime wrapper over the C API (onnxruntime.xcframework).
/// Serialize all calls — ORT sessions are not safe for concurrent Run.
public enum ORT {

    public static let api: UnsafePointer<OrtApi> = {
        guard let base = OrtGetApiBase() else { fatalError("OrtGetApiBase failed") }
        guard let api = base.pointee.GetApi(UInt32(ORT_API_VERSION)) else {
            fatalError("OrtApiBase.GetApi failed")
        }
        return api
    }()

    public final class Env {
        var handle: OpaquePointer?
        public init() throws {
            var out: OpaquePointer?
            try check(api.pointee.CreateEnv(ORT_LOGGING_LEVEL_WARNING, "vieneu", &out))
            handle = out
        }
        deinit {
            if let h = handle { api.pointee.ReleaseEnv(h) }
        }
    }

    public enum TensorData {
        case float([Float])
        case int32([Int32])
        case int64([Int64])

        var elementType: ONNXTensorElementDataType {
            switch self {
            case .float: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
            case .int32: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
            case .int64: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
            }
        }
        var byteCount: Int {
            switch self {
            case .float(let a): return a.count * MemoryLayout<Float>.size
            case .int32(let a): return a.count * MemoryLayout<Int32>.size
            case .int64(let a): return a.count * MemoryLayout<Int64>.size
            }
        }
        var count: Int {
            switch self {
            case .float(let a): return a.count
            case .int32(let a): return a.count
            case .int64(let a): return a.count
            }
        }
    }

    /// An OrtValue plus shape/type, readable after Run.
    public final class Value {
        var ort: OpaquePointer?
        var ownedBuffer: UnsafeMutableRawPointer?
        public private(set) var shape: [Int64] = []
        public private(set) var elementType: ONNXTensorElementDataType = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED

        init(_ v: OpaquePointer?) { ort = v }

        deinit {
            if let v = ort { ORT.api.pointee.ReleaseValue(v) }
            if let b = ownedBuffer { free(b) }
        }

        private func dataPointer() throws -> UnsafeMutableRawPointer {
            var ptr: UnsafeMutableRawPointer?
            try ORT.check(ORT.api.pointee.GetTensorMutableData(ort, &ptr))
            guard let p = ptr else { throw ORTError.nullData }
            return p
        }

        public func floats() throws -> [Float] {
            guard elementType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT else {
                throw ORTError.unexpectedType("expected float tensor")
            }
            let n = shape.reduce(Int64(1), *)
            return Array(UnsafeBufferPointer(start: try dataPointer().assumingMemoryBound(to: Float.self), count: Int(n)))
        }

        public func int64s() throws -> [Int64] {
            guard elementType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 else {
                throw ORTError.unexpectedType("expected int64 tensor")
            }
            let n = shape.reduce(Int64(1), *)
            return Array(UnsafeBufferPointer(start: try dataPointer().assumingMemoryBound(to: Int64.self), count: Int(n)))
        }

        public func int32s() throws -> [Int32] {
            guard elementType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 else {
                throw ORTError.unexpectedType("expected int32 tensor")
            }
            let n = shape.reduce(Int64(1), *)
            return Array(UnsafeBufferPointer(start: try dataPointer().assumingMemoryBound(to: Int32.self), count: Int(n)))
        }
    }

    /// Session input: fresh tensor data or an existing OrtValue (KV cache).
    public enum Input {
        case tensor(TensorData, shape: [Int64])
        case value(Value)
    }

    public final class Session {
        private var handle: OpaquePointer?
        private var allocator: UnsafeMutablePointer<OrtAllocator>?
        private var memInfo: OpaquePointer?
        private let env: Env
        private let options: OpaquePointer?
        public private(set) var inputNames: [String] = []
        public private(set) var outputNames: [String] = []

        public init(env: Env, modelPath: String, intraOpThreads: Int32 = 0) throws {
            self.env = env
            let api = ORT.api
            var so: OpaquePointer?
            try ORT.check(api.pointee.CreateSessionOptions(&so))
            options = so
            try ORT.check(api.pointee.SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL))
            if intraOpThreads > 0 {
                try ORT.check(api.pointee.SetIntraOpNumThreads(so, intraOpThreads))
            }
            try ORT.check(api.pointee.AddSessionConfigEntry(so, "session.intra_op.allow_spinning", "0"))
            var sess: OpaquePointer?
            try modelPath.withCString { path in
                try ORT.check(api.pointee.CreateSession(env.handle, path, so, &sess))
            }
            handle = sess
            var alloc: UnsafeMutablePointer<OrtAllocator>?
            try ORT.check(api.pointee.GetAllocatorWithDefaultOptions(&alloc))
            allocator = alloc
            var mi: OpaquePointer?
            try ORT.check(api.pointee.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi))
            memInfo = mi

            // Enumerate input/output names once.
            var nIn = 0, nOut = 0
            try ORT.check(api.pointee.SessionGetInputCount(sess, &nIn))
            try ORT.check(api.pointee.SessionGetOutputCount(sess, &nOut))
            for i in 0..<nIn { inputNames.append(try Self.ioName(sess, index: i, isInput: true)) }
            for i in 0..<nOut { outputNames.append(try Self.ioName(sess, index: i, isInput: false)) }
        }

        private static func ioName(_ sess: OpaquePointer?,
                                   index: Int, isInput: Bool) throws -> String {
            var alloc: UnsafeMutablePointer<OrtAllocator>?
            try ORT.check(ORT.api.pointee.GetAllocatorWithDefaultOptions(&alloc))
            var name: UnsafeMutablePointer<CChar>?
            let st = isInput
                ? ORT.api.pointee.SessionGetInputName(sess, index, alloc, &name)
                : ORT.api.pointee.SessionGetOutputName(sess, index, alloc, &name)
            try ORT.check(st)
            defer { alloc?.pointee.Free(alloc, name) }
            return String(cString: name!)
        }

        deinit {
            let api = ORT.api
            if let h = handle { api.pointee.ReleaseSession(h) }
            if let o = options { api.pointee.ReleaseSessionOptions(o) }
            if let m = memInfo { api.pointee.ReleaseMemoryInfo(m) }
        }

        /// Create an OrtValue that owns a private copy of `data` — for tensors
        /// that must persist across runs (e.g. codec streaming state).
        public func makeOwnedValue(_ data: TensorData, shape: [Int64]) throws -> Value {
            guard let mi = memInfo else { throw ORTError.sessionClosed }
            let ptr = UnsafeMutableRawPointer.allocate(byteCount: data.byteCount, alignment: 16)
            switch data {
            case .float(let a): a.withUnsafeBytes { ptr.copyMemory(from: $0.baseAddress!, byteCount: data.byteCount) }
            case .int32(let a): a.withUnsafeBytes { ptr.copyMemory(from: $0.baseAddress!, byteCount: data.byteCount) }
            case .int64(let a): a.withUnsafeBytes { ptr.copyMemory(from: $0.baseAddress!, byteCount: data.byteCount) }
            }
            var dims = shape
            var v: OpaquePointer?
            try ORT.check(ORT.api.pointee.CreateTensorWithDataAsOrtValue(
                mi, ptr, data.byteCount, &dims, shape.count, data.elementType, &v))
            let val = Value(v)
            val.ownedBuffer = ptr
            try val.readShapeAndType()
            return val
        }

        /// Run with named inputs (dict order irrelevant — names drive binding).
        /// `orderedOutputNames` defaults to the session's full output list.
        @discardableResult
        public func run(_ inputs: [String: Input],
                        outputNames: [String]? = nil) throws -> [String: Value] {
            let api = ORT.api
            guard let sess = handle, let mi = memInfo else { throw ORTError.sessionClosed }
            let wantedOutputs = outputNames ?? self.outputNames

            // Stable input order = session input order; C strings must outlive Run.
            let presentNames = inputNames.filter { inputs[$0] != nil }
            let inNameC = presentNames.map { strdup($0) }
            defer { for n in inNameC { free(n) } }
            let inNamePtrs = inNameC.map { $0.map { UnsafePointer($0) } }
            var inValues = [OpaquePointer?]()
            var owned: [OpaquePointer] = []
            var buffers: [(UnsafeMutableRawPointer, Int)] = []

            defer {
                for v in owned { api.pointee.ReleaseValue(v) }
                for (p, _) in buffers { free(p) }
            }

            for name in presentNames {
                guard let inp = inputs[name] else { continue }
                switch inp {
                case .value(let val):
                    inValues.append(val.ort)
                case .tensor(let data, let shape):
                    let ptr = UnsafeMutableRawPointer.allocate(byteCount: data.byteCount, alignment: 16)
                    buffers.append((ptr, data.byteCount))
                    switch data {
                    case .float(let a): a.withUnsafeBytes { ptr.copyMemory(from: $0.baseAddress!, byteCount: data.byteCount) }
                    case .int32(let a): a.withUnsafeBytes { ptr.copyMemory(from: $0.baseAddress!, byteCount: data.byteCount) }
                    case .int64(let a): a.withUnsafeBytes { ptr.copyMemory(from: $0.baseAddress!, byteCount: data.byteCount) }
                    }
                    var dims = shape
                    var v: OpaquePointer?
                    try ORT.check(api.pointee.CreateTensorWithDataAsOrtValue(
                        mi, ptr, data.byteCount, &dims, shape.count, data.elementType, &v))
                    inValues.append(v)
                    if let v = v { owned.append(v) }
                }
            }

            var outPtrs = [OpaquePointer?](repeating: nil, count: wantedOutputs.count)
            let outNameC = wantedOutputs.map { strdup($0) }
            defer { for n in outNameC { free(n) } }
            let outNamePtrs = outNameC.map { $0.map { UnsafePointer($0) } }

            let status = api.pointee.Run(
                sess, nil,
                inNamePtrs, inValues, inNamePtrs.count,
                outNamePtrs, wantedOutputs.count, &outPtrs)
            try ORT.check(status)

            var result: [String: Value] = [:]
            for (i, name) in wantedOutputs.enumerated() {
                let v = Value(outPtrs[i])
                outPtrs[i] = nil
                try v.readShapeAndType()
                result[name] = v
            }
            return result
        }
    }

    static func check(_ status: OpaquePointer?) throws {
        guard let s = status else { return }
        defer { api.pointee.ReleaseStatus(s) }
        let msg = api.pointee.GetErrorMessage(s).map { String(cString: $0) } ?? "unknown"
        throw ORTError.status(msg)
    }
}

public enum ORTError: Error, CustomStringConvertible {
    case status(String)
    case unexpectedType(String)
    case nullData
    case sessionClosed
    public var description: String {
        switch self {
        case .status(let m): return "ORT error: \(m)"
        case .unexpectedType(let m): return "ORT type error: \(m)"
        case .nullData: return "ORT null tensor data"
        case .sessionClosed: return "ORT session closed"
        }
    }
}

private extension ORT.Value {
    func readShapeAndType() throws {
        var info: OpaquePointer?
        try ORT.check(ORT.api.pointee.GetTensorTypeAndShape(ort, &info))
        defer { ORT.api.pointee.ReleaseTensorTypeAndShapeInfo(info) }
        var count = 0
        try ORT.check(ORT.api.pointee.GetDimensionsCount(info, &count))
        var dims = [Int64](repeating: 0, count: count)
        try ORT.check(ORT.api.pointee.GetDimensions(info, &dims, count))
        shape = dims
        var et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED
        try ORT.check(ORT.api.pointee.GetTensorElementType(info, &et))
        elementType = et
    }
}
