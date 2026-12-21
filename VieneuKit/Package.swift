// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "VieneuKit",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
    ],
    products: [
        .library(name: "VieneuKit", targets: ["VieneuKit"]),
    ],
    targets: [
        .binaryTarget(name: "SeaG2P", path: "Frameworks/SeaG2P.xcframework"),
        .binaryTarget(name: "onnxruntime", path: "Frameworks/onnxruntime.xcframework"),
        .target(
            name: "SeaG2PC",
            dependencies: ["SeaG2P"],
            path: "Sources/SeaG2PC"
        ),
        .target(
            name: "ONNXRuntimeC",
            dependencies: ["onnxruntime"],
            path: "Sources/ONNXRuntimeC"
        ),
        .target(
            name: "VieneuKit",
            dependencies: ["SeaG2PC", "ONNXRuntimeC"],
            path: "Sources/VieneuKit"
        ),
        .executableTarget(
            name: "vieneu-cli",
            dependencies: ["VieneuKit"],
            path: "Sources/vieneu-cli",
            linkerSettings: [.linkedLibrary("c++")]
        ),
    ]
)
